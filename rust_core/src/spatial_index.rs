use pyo3::prelude::*;
use std::collections::HashMap;

#[derive(Clone, Debug)]
struct SpatialEntry {
    id: String,
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
    z_index: i64,
    order: u64,
    node_idx: usize,
    alive: bool,
}

#[derive(Clone, Debug)]
struct QuadNode {
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
    depth: usize,
    items: Vec<usize>,
    children: Option<[usize; 4]>,
}

impl QuadNode {
    fn new(min_x: f64, min_y: f64, max_x: f64, max_y: f64, depth: usize) -> Self {
        Self {
            min_x,
            min_y,
            max_x,
            max_y,
            depth,
            items: Vec::new(),
            children: None,
        }
    }

    #[inline]
    fn child_quadrant(&self, x0: f64, y0: f64, x1: f64, y1: f64) -> Option<usize> {
        if x0 < self.min_x || x1 > self.max_x || y0 < self.min_y || y1 > self.max_y {
            return None;
        }
        let mid_x = 0.5 * (self.min_x + self.max_x);
        let mid_y = 0.5 * (self.min_y + self.max_y);
        let col = if x1 <= mid_x {
            0
        } else if x0 >= mid_x {
            1
        } else {
            return None;
        };
        let row = if y1 <= mid_y {
            0
        } else if y0 >= mid_y {
            2
        } else {
            return None;
        };
        Some(row + col)
    }
}

#[inline]
fn normalize_bounds(min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> (f64, f64, f64, f64) {
    let (x0, x1) = if min_x <= max_x {
        (min_x, max_x)
    } else {
        (max_x, min_x)
    };
    let (y0, y1) = if min_y <= max_y {
        (min_y, max_y)
    } else {
        (max_y, min_y)
    };
    (x0, y0, x1, y1)
}

#[pyclass]
pub struct RustSpatialIndex {
    default_bounds: (f64, f64, f64, f64),
    max_items: usize,
    max_depth: usize,
    nodes: Vec<QuadNode>,
    entries: Vec<SpatialEntry>,
    free_slots: Vec<usize>,
    id_to_slot: HashMap<String, usize>,
    next_order: u64,
}

impl RustSpatialIndex {
    pub fn new_inner(
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
        max_items: usize,
        max_depth: usize,
    ) -> Self {
        let (x0, y0, mut x1, mut y1) = normalize_bounds(min_x, min_y, max_x, max_y);
        if (x1 - x0).abs() < 1.0 {
            x1 = x0 + 1000.0;
        }
        if (y1 - y0).abs() < 1.0 {
            y1 = y0 + 1000.0;
        }
        let mut idx = Self {
            default_bounds: (x0, y0, x1, y1),
            max_items: max_items.max(2),
            max_depth: max_depth.clamp(1, 16),
            nodes: Vec::with_capacity(64),
            entries: Vec::new(),
            free_slots: Vec::new(),
            id_to_slot: HashMap::new(),
            next_order: 0,
        };
        idx.nodes.push(QuadNode::new(x0, y0, x1, y1, 0));
        idx
    }

    fn reset_tree_with_bounds(&mut self, min_x: f64, min_y: f64, max_x: f64, max_y: f64) {
        self.nodes.clear();
        self.entries.clear();
        self.free_slots.clear();
        self.id_to_slot.clear();
        self.next_order = 0;
        self.nodes.push(QuadNode::new(min_x, min_y, max_x, max_y, 0));
    }

    fn split_node(&mut self, node_idx: usize) {
        let (min_x, min_y, max_x, max_y, depth) = {
            let n = &self.nodes[node_idx];
            if n.children.is_some() || n.depth >= self.max_depth {
                return;
            }
            (n.min_x, n.min_y, n.max_x, n.max_y, n.depth)
        };
        let mid_x = 0.5 * (min_x + max_x);
        let mid_y = 0.5 * (min_y + max_y);
        let child_depth = depth + 1;
        let base = self.nodes.len();
        self.nodes
            .push(QuadNode::new(min_x, min_y, mid_x, mid_y, child_depth));
        self.nodes
            .push(QuadNode::new(mid_x, min_y, max_x, mid_y, child_depth));
        self.nodes
            .push(QuadNode::new(min_x, mid_y, mid_x, max_y, child_depth));
        self.nodes
            .push(QuadNode::new(mid_x, mid_y, max_x, max_y, child_depth));
        let children = [base, base + 1, base + 2, base + 3];
        self.nodes[node_idx].children = Some(children);

        let old_items = std::mem::take(&mut self.nodes[node_idx].items);
        let mut keep_here = Vec::new();
        for slot in old_items {
            let (alive, x0, y0, x1, y1) = {
                let e = &self.entries[slot];
                (e.alive, e.min_x, e.min_y, e.max_x, e.max_y)
            };
            if !alive {
                continue;
            }
            if let Some(q) = self.nodes[node_idx].child_quadrant(x0, y0, x1, y1) {
                let child_idx = children[q];
                self.entries[slot].node_idx = child_idx;
                self.nodes[child_idx].items.push(slot);
            } else {
                self.entries[slot].node_idx = node_idx;
                keep_here.push(slot);
            }
        }
        self.nodes[node_idx].items = keep_here;
    }

    fn insert_slot(&mut self, slot: usize) {
        let (x0, y0, x1, y1) = {
            let e = &self.entries[slot];
            (e.min_x, e.min_y, e.max_x, e.max_y)
        };
        let mut cur = 0usize;
        loop {
            if let Some(children) = self.nodes[cur].children {
                if let Some(q) = self.nodes[cur].child_quadrant(x0, y0, x1, y1) {
                    cur = children[q];
                    continue;
                }
                self.entries[slot].node_idx = cur;
                self.nodes[cur].items.push(slot);
                return;
            }
            self.entries[slot].node_idx = cur;
            self.nodes[cur].items.push(slot);
            if self.nodes[cur].items.len() > self.max_items
                && self.nodes[cur].depth < self.max_depth
            {
                self.split_node(cur);
            }
            return;
        }
    }

    pub fn upsert_inner(
        &mut self,
        id: String,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
        z_index: i64,
    ) {
        if self.id_to_slot.contains_key(&id) {
            self.remove_by_key(&id);
        }
        let (x0, y0, x1, y1) = normalize_bounds(min_x, min_y, max_x, max_y);
        let order = self.next_order;
        self.next_order = self.next_order.wrapping_add(1);
        let entry = SpatialEntry {
            id: id.clone(),
            min_x: x0,
            min_y: y0,
            max_x: x1,
            max_y: y1,
            z_index,
            order,
            node_idx: 0,
            alive: true,
        };
        let slot = if let Some(free) = self.free_slots.pop() {
            self.entries[free] = entry;
            free
        } else {
            let idx = self.entries.len();
            self.entries.push(entry);
            idx
        };
        self.id_to_slot.insert(id, slot);
        self.insert_slot(slot);
    }

    pub fn remove_by_key(&mut self, id: &str) -> bool {
        let Some(slot) = self.id_to_slot.remove(id) else {
            return false;
        };
        let node_idx = self.entries[slot].node_idx;
        self.entries[slot].alive = false;
        if let Some(node) = self.nodes.get_mut(node_idx) {
            if let Some(pos) = node.items.iter().position(|&idx| idx == slot) {
                node.items.swap_remove(pos);
            }
        }
        self.free_slots.push(slot);
        true
    }

    fn query_aabb_slots(&self, qx0: f64, qy0: f64, qx1: f64, qy1: f64) -> Vec<usize> {
        if self.nodes.is_empty() || self.id_to_slot.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut stack = Vec::with_capacity(self.max_depth * 3 + 4);
        stack.push(0usize);
        while let Some(node_idx) = stack.pop() {
            let node = &self.nodes[node_idx];
            for &slot in &node.items {
                let e = &self.entries[slot];
                if e.alive
                    && e.max_x >= qx0
                    && e.min_x <= qx1
                    && e.max_y >= qy0
                    && e.min_y <= qy1
                {
                    out.push(slot);
                }
            }
            if let Some(children) = node.children {
                for &c_idx in &children {
                    let c = &self.nodes[c_idx];
                    if c.max_x >= qx0 && c.min_x <= qx1 && c.max_y >= qy0 && c.min_y <= qy1 {
                        stack.push(c_idx);
                    }
                }
            }
        }
        out
    }

    pub fn query_point_inner(&self, px: f64, py: f64, tolerance: f64) -> Vec<String> {
        let tol = tolerance.max(0.0);
        let mut slots = self.query_aabb_slots(px - tol, py - tol, px + tol, py + tol);
        slots.sort_by(|&a, &b| {
            let ea = &self.entries[a];
            let eb = &self.entries[b];
            eb.z_index
                .cmp(&ea.z_index)
                .then_with(|| eb.order.cmp(&ea.order))
        });
        slots
            .into_iter()
            .map(|s| self.entries[s].id.clone())
            .collect()
    }

    /// Exact AABB-vs-Circle candidate query for Stroke/Region Eraser (`O(log N)` average).
    pub fn query_eraser_circle_inner(&self, cx: f64, cy: f64, radius: f64) -> Vec<String> {
        let r = radius.max(1.0);
        let r_sq = r * r;
        let mut slots = self.query_aabb_slots(cx - r, cy - r, cx + r, cy + r);
        slots.retain(|&s| {
            let e = &self.entries[s];
            let nearest_x = cx.clamp(e.min_x, e.max_x);
            let nearest_y = cy.clamp(e.min_y, e.max_y);
            let dx = cx - nearest_x;
            let dy = cy - nearest_y;
            dx * dx + dy * dy <= r_sq
        });
        slots.sort_by(|&a, &b| {
            let ea = &self.entries[a];
            let eb = &self.entries[b];
            eb.z_index
                .cmp(&ea.z_index)
                .then_with(|| eb.order.cmp(&ea.order))
        });
        slots
            .into_iter()
            .map(|s| self.entries[s].id.clone())
            .collect()
    }

    pub fn query_rect_inner(&self, rx: f64, ry: f64, rw: f64, rh: f64) -> Vec<String> {
        let qx0 = rx.min(rx + rw);
        let qx1 = rx.max(rx + rw);
        let qy0 = ry.min(ry + rh);
        let qy1 = ry.max(ry + rh);
        let mut slots = self.query_aabb_slots(qx0, qy0, qx1, qy1);
        slots.sort_by(|&a, &b| {
            let ea = &self.entries[a];
            let eb = &self.entries[b];
            ea.z_index
                .cmp(&eb.z_index)
                .then_with(|| ea.order.cmp(&eb.order))
        });
        slots
            .into_iter()
            .map(|s| self.entries[s].id.clone())
            .collect()
    }

    pub fn len_inner(&self) -> usize {
        self.id_to_slot.len()
    }
}

#[pymethods]
impl RustSpatialIndex {
    #[new]
    #[pyo3(signature = (
        min_x = -50000.0,
        min_y = -50000.0,
        max_x = 50000.0,
        max_y = 50000.0,
        max_items = 12,
        max_depth = 8
    ))]
    fn new(
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
        max_items: usize,
        max_depth: usize,
    ) -> Self {
        Self::new_inner(min_x, min_y, max_x, max_y, max_items, max_depth)
    }

    fn clear(&mut self) {
        let (x0, y0, x1, y1) = self.default_bounds;
        self.reset_tree_with_bounds(x0, y0, x1, y1);
    }

    fn rebuild(&mut self, items: Vec<(String, f64, f64, f64, f64, i64)>) {
        let (mut rx0, mut ry0, mut rx1, mut ry1) = self.default_bounds;
        for &(_, min_x, min_y, max_x, max_y, _) in &items {
            let (x0, y0, x1, y1) = normalize_bounds(min_x, min_y, max_x, max_y);
            if x0 < rx0 {
                rx0 = x0 - 64.0;
            }
            if y0 < ry0 {
                ry0 = y0 - 64.0;
            }
            if x1 > rx1 {
                rx1 = x1 + 64.0;
            }
            if y1 > ry1 {
                ry1 = y1 + 64.0;
            }
        }
        self.reset_tree_with_bounds(rx0, ry0, rx1, ry1);
        self.entries.reserve(items.len());
        self.id_to_slot.reserve(items.len());
        for (id, min_x, min_y, max_x, max_y, z_index) in items {
            self.upsert_inner(id, min_x, min_y, max_x, max_y, z_index);
        }
    }

    fn upsert(
        &mut self,
        id: String,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
        z_index: i64,
    ) {
        self.upsert_inner(id, min_x, min_y, max_x, max_y, z_index);
    }

    fn remove(&mut self, id: String) -> bool {
        self.remove_by_key(&id)
    }

    #[pyo3(signature = (px, py, tolerance = 10.0))]
    fn query_point(&self, px: f64, py: f64, tolerance: f64) -> Vec<String> {
        self.query_point_inner(px, py, tolerance)
    }

    #[pyo3(signature = (cx, cy, radius = 32.0))]
    fn query_eraser_circle(&self, cx: f64, cy: f64, radius: f64) -> Vec<String> {
        self.query_eraser_circle_inner(cx, cy, radius)
    }

    fn query_rect(&self, rx: f64, ry: f64, rw: f64, rh: f64) -> Vec<String> {
        self.query_rect_inner(rx, ry, rw, rh)
    }

    fn len(&self) -> usize {
        self.len_inner()
    }

    fn __len__(&self) -> usize {
        self.len_inner()
    }
}
