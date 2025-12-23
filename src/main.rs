use rand::Rng;
use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap, HashSet};

// --- Core Data Structures ---

#[derive(Debug, Clone)]
struct Node {
    id: usize,
    vector: Vec<f32>,
    // Adjacency list: layer_index -> list of neighbor IDs
    layers: Vec<Vec<usize>>,
}

#[derive(Debug)]
pub struct HNSW {
    layers: Vec<HashMap<usize, Node>>, // Storage for nodes per layer (conceptually)
    nodes: HashMap<usize, Node>,       // Actual owner of data
    entry_point: Option<usize>,
    max_layers: usize,
    m: usize,               // Max neighbors per node
    ef_construction: usize, // Size of the dynamic candidate list
}

// Helper for Priority Queue to order by distance (Min-Heap behavior)
#[derive(Debug, Clone, Copy, PartialEq)]
struct Candidate {
    id: usize,
    distance: f32,
}

// We need custom ordering because f32 doesn't implement Ord
impl Eq for Candidate {}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        // Reverse ordering for Min-Heap (closest first)
        other.distance.partial_cmp(&self.distance)
    }
}
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.partial_cmp(other).unwrap_or(Ordering::Equal)
    }
}

impl HNSW {
    pub fn new(m: usize, ef_construction: usize) -> Self {
        HNSW {
            layers: vec![],
            nodes: HashMap::new(),
            entry_point: None,
            max_layers: 0,
            m,
            ef_construction,
        }
    }

    // --- Distance Metric (Euclidean) ---
    fn distance(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f32>()
            .sqrt()
    }

    // --- Insertion Logic ---
    pub fn insert(&mut self, id: usize, vector: Vec<f32>) {
        let level = self.random_level();
        let mut new_node = Node {
            id,
            vector: vector.clone(),
            layers: vec![vec![]; level + 1],
        };

        // If graph is empty, this is the entry point
        if self.entry_point.is_none() {
            self.nodes.insert(id, new_node);
            self.entry_point = Some(id);
            self.max_layers = level;
            return;
        }

        let mut curr_entry = self.entry_point.unwrap();
        let max_level = self.max_layers;

        // 1. Zoom down from the top layer to the layer where the new node appears
        // This is a greedy search just to find the closest entry point
        for l in (level + 1..=max_level).rev() {
            let (next_entry, _next_dist) = self.greedy_search_layer(curr_entry, &vector, l);
            curr_entry = next_entry;
        }

        // 2. From the new node's top layer down to 0, find neighbors and link
        for l in (0..=level).rev() {
            // Search for nearest neighbors at this layer
            let neighbors = self.search_layer(curr_entry, &vector, self.ef_construction, l);
            
            // Connect bidirectional
            let selected_neighbors: Vec<usize> = neighbors.into_iter()
                .take(self.m)
                .map(|c| c.id)
                .collect();

            new_node.layers[l] = selected_neighbors.clone();
            
            // Add back-links
            for neighbor_id in &selected_neighbors {
                if let Some(node) = self.nodes.get_mut(neighbor_id) {
                    if node.layers.len() > l {
                         node.layers[l].push(id);
                         // Note: In production code, you must prune connections if > M_max
                    }
                }
            }
            
            // Update current entry for the next layer down
            if let Some(first) = selected_neighbors.first() {
                curr_entry = *first;
            }
        }

        self.nodes.insert(id, new_node);

        // Update global entry point if the new node is higher
        if level > self.max_layers {
            self.max_layers = level;
            self.entry_point = Some(id);
        }
    }

    // --- Search Logic (K-Nearest Neighbors) ---
    pub fn search(&self, query: &[f32], k: usize) -> Vec<(usize, f32)> {
        if self.entry_point.is_none() {
            return vec![];
        }

        let mut curr_entry = self.entry_point.unwrap();
        
        // 1. Coarse search: Go down to layer 0
        for l in (1..=self.max_layers).rev() {
            let (next, _) = self.greedy_search_layer(curr_entry, query, l);
            curr_entry = next;
        }

        // 2. Fine search: Full search on layer 0
        let candidates = self.search_layer(curr_entry, query, self.ef_construction.max(k), 0);
        
        candidates.into_iter()
            .take(k)
            .map(|c| (c.id, c.distance))
            .collect()
    }

    // --- Helper: Simple Greedy Search (Single Best) ---
    fn greedy_search_layer(&self, entry: usize, query: &[f32], layer: usize) -> (usize, f32) {
        let mut curr = entry;
        let mut curr_dist = Self::distance(query, &self.nodes[&curr].vector);

        loop {
            let mut changed = false;
            // Look at neighbors in this layer
            if let Some(node) = self.nodes.get(&curr) {
                if layer < node.layers.len() {
                    for &neighbor_id in &node.layers[layer] {
                        if let Some(neighbor) = self.nodes.get(&neighbor_id) {
                            let d = Self::distance(query, &neighbor.vector);
                            if d < curr_dist {
                                curr = neighbor_id;
                                curr_dist = d;
                                changed = true;
                            }
                        }
                    }
                }
            }
            if !changed { break; }
        }
        (curr, curr_dist)
    }

    // --- Helper: Beam Search (Find Multiple Candidates) ---
    fn search_layer(&self, entry: usize, query: &[f32], ef: usize, layer: usize) -> BinaryHeap<Candidate> {
        let mut visited = HashSet::new();
        let mut candidates = BinaryHeap::new(); // Max-heap behavior wrapper (or use Reverse)
        let mut results = BinaryHeap::new();             // Stores nearest found so far

        let dist = Self::distance(query, &self.nodes[&entry].vector);
        visited.insert(entry);
        
        // We use Reverse to make BinaryHeap act as a MinHeap for the queue
        // But for `results`, we actually want to keep the closest, so standard sorting helps prune
        let start = Candidate { id: entry, distance: dist };
        candidates.push(std::cmp::Reverse(start)); 
        results.push(start);

        while let Some(Reverse(current)) = candidates.pop() {
            // Lower bound pruning: if the closest candidate in queue is worse than 
            // the worst result we've decided to keep, stop.
            if results.len() >= ef {
                 // The "worst" (furthest) in our result set is at the top of the max-heap
                 if let Some(worst_result) = results.peek() {
                     if current.distance > worst_result.distance {
                         break;
                     }
                 }
            }

            if let Some(node) = self.nodes.get(&current.id) {
                if layer < node.layers.len() {
                    for &neighbor_id in &node.layers[layer] {
                        if !visited.contains(&neighbor_id) {
                            visited.insert(neighbor_id);
                            if let Some(neighbor) = self.nodes.get(&neighbor_id) {
                                let d = Self::distance(query, &neighbor.vector);
                                let cand = Candidate { id: neighbor_id, distance: d };
                                
                                // Add to results if we have room or it's better than the worst
                                if results.len() < ef || d < results.peek().unwrap().distance {
                                    results.push(cand);
                                    candidates.push(std::cmp::Reverse(cand));
                                    
                                    if results.len() > ef {
                                        results.pop(); // Remove furthest
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        results
    }

    // Determines the height of the node based on geometric distribution
    fn random_level(&self) -> usize {
        let mut rng = rand::rng();
        let mut level = 0;
        // The constant 0.5 can be tuned (1/ln(M) is usually optimal)
        while rng.random::<f32>() < 0.5 && level < 16 {
            level += 1;
        }
        level
    }
}

// --- Usage Example ---
fn main() {
    let mut hnsw = HNSW::new(5, 10); // M=5, ef=10

    // Insert dummy data
    hnsw.insert(0, vec![1.0, 1.0]);
    hnsw.insert(1, vec![2.0, 2.0]);
    hnsw.insert(2, vec![10.0, 10.0]);
    hnsw.insert(3, vec![11.0, 11.0]);

    // Search
    let results = hnsw.search(&vec![1.1, 1.1], 2);
    println!("Nearest neighbors to [1.1, 1.1]: {:?}", results);
    // Expected: 0 (dist ~0.14) and 1 (dist ~1.27)
}