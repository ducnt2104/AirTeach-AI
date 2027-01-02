use crate::ffi_guard::catch_ffi_panic;
use glam::{Mat4, Quat, Vec3, Vec4};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};

const SOLID_CYCLE_ORDER: [&str; 8] = [
    "PYRAMID_SABCD",
    "BOX",
    "CUBE",
    "PYRAMID_SABC",
    "PRISM_ABC",
    "CYLINDER",
    "CONE",
    "SPHERE",
];

#[derive(Clone, Debug)]
struct Vertex3D {
    label: String,
    pos: Vec3,
    is_special: bool,
    visible_label: bool,
}

#[derive(Clone, Debug)]
struct Face3D {
    vertex_indices: Vec<usize>,
    normal: Vec3,
    center: Vec3,
}

#[derive(Clone, Debug)]
struct SolidEdge {
    a_idx: usize,
    b_idx: usize,
    adj_faces: Vec<usize>,
    kind: String,
    /// Optional forced visibility override (e.g. cylinder/cone internal axis = Some(false))
    forced_visible: Option<bool>,
}

#[derive(Clone, Debug)]
struct CustomSegment {
    a_label: String,
    b_label: String,
    kind: String, // "custom_segment" | "infinite_line" | "extended_edge"
    extend_start: f32,
    extend_end: f32,
}

#[derive(Clone, Debug)]
struct CuttingPlane {
    name: String,
    normal: Vec3,
    center: Vec3,
    d: f32,
    half_extent: f32,
}

impl CuttingPlane {
    fn from_normal_and_center(name: String, normal: Vec3, center: Vec3, half_extent: f32) -> Self {
        let n = if normal.is_finite() && normal.length_squared() >= 1e-9 {
            normal.normalize()
        } else {
            Vec3::Y
        };
        let safe_center = if center.is_finite() { center } else { Vec3::ZERO };
        let safe_extent = if half_extent.is_finite() && half_extent > 0.1 {
            half_extent.clamp(0.25, 10.0)
        } else {
            2.15
        };
        let d = -n.dot(safe_center);
        Self {
            name,
            normal: n,
            center: safe_center,
            d: if d.is_finite() { d } else { 0.0 },
            half_extent: safe_extent,
        }
    }

    fn basis(&self) -> (Vec3, Vec3) {
        let n = if self.normal.is_finite() && self.normal.length_squared() >= 1e-9 {
            self.normal.normalize()
        } else {
            Vec3::Y
        };
        let ref_v = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        let u_raw = ref_v.cross(n);
        let u = if u_raw.is_finite() && u_raw.length_squared() >= 1e-9 {
            u_raw.normalize()
        } else {
            Vec3::X
        };
        let v_raw = n.cross(u);
        let v = if v_raw.is_finite() && v_raw.length_squared() >= 1e-9 {
            v_raw.normalize()
        } else {
            Vec3::Z
        };
        (u, v)
    }
}

#[derive(Clone, Debug)]
struct SphereOverlay {
    center: Vec3,
    radius: f32,
}

#[derive(Serialize)]
struct SnapshotVertex {
    label: String,
    pos3d: [f32; 3],
    screen2d: [f32; 2],
    depth: f32,
    is_special: bool,
}

#[derive(Serialize)]
struct SnapshotEdge {
    a: String,
    b: String,
    p1_2d: [f32; 2],
    p2_2d: [f32; 2],
    visible: bool,
    kind: String,
}

#[derive(Serialize)]
struct SnapshotPlane {
    name: String,
    quad2d: Vec<[f32; 2]>,
    normal3d: [f32; 3],
    d: f32,
}

#[derive(Serialize)]
struct SnapshotCrossSection {
    plane_name: String,
    points2d: Vec<[f32; 2]>,
    points3d: Vec<[f32; 3]>,
    color_rgba: [u8; 4],
    color_name: String,
    area: f32,
}

#[derive(Serialize)]
struct SnapshotSphere {
    center3d: [f32; 3],
    center2d: [f32; 2],
    radius3d: f32,
    radius_px: f32,
    wireframe_rings2d: Vec<Vec<[f32; 2]>>,
    circle_intersections2d: Vec<Vec<[f32; 2]>>,
    circle_intersections3d: Vec<Vec<[f32; 3]>>,
}

#[derive(Serialize)]
struct RenderSnapshot {
    solid_kind: String,
    solid_label_vi: String,
    camera_yaw_deg: f32,
    camera_pitch_deg: f32,
    camera_zoom: f32,
    dpi_scale: f32,
    vertices: Vec<SnapshotVertex>,
    edges: Vec<SnapshotEdge>,
    planes: Vec<SnapshotPlane>,
    cross_sections: Vec<SnapshotCrossSection>,
    sphere: Option<SnapshotSphere>,
}

#[derive(Deserialize)]
struct CommandEnvelope {
    action: String,
    #[serde(default)]
    params: serde_json::Value,
}

#[derive(Serialize)]
struct CommandResult {
    ok: bool,
    message_vi: String,
    action: String,
}

fn canonical_solid_kind(raw: &str) -> Option<&'static str> {
    let cleaned = raw
        .trim()
        .to_ascii_uppercase()
        .replace([' ', '-', '.'], "_");
    match cleaned.as_str() {
        "BOX" | "HINH_HOP" | "HOP" | "RECTANGULAR_BOX" | "ABCD_A'B'C'D'" => Some("BOX"),
        "CUBE" | "HINH_LAP_PHUONG" | "LAP_PHUONG" => Some("CUBE"),
        "PYRAMID_SABCD" | "PYRAMID" | "S_ABCD" | "CHOP_SABCD" | "HINH_CHOP_SABCD"
        | "HINH_CHOP_TU_GIAC" => Some("PYRAMID_SABCD"),
        "PYRAMID_SABC" | "S_ABC" | "CHOP_SABC" | "HINH_CHOP_SABC" | "TETRAHEDRON" | "TU_DIEN" => {
            Some("PYRAMID_SABC")
        }
        "PRISM_ABC" | "PRISM" | "LANG_TRU" | "HINH_LANG_TRU" | "ABC_A'B'C'" => Some("PRISM_ABC"),
        "CYLINDER" | "HINH_TRU" | "TRU" => Some("CYLINDER"),
        "CONE" | "HINH_NON" | "NON" => Some("CONE"),
        "SPHERE" | "HINH_CAU" | "MAT_CAU" => Some("SPHERE"),
        _ => None,
    }
}

fn solid_label_vi(kind: &str) -> &'static str {
    match kind {
        "BOX" => "Hình hộp ABCD.A'B'C'D'",
        "CUBE" => "Hình lập phương ABCD.A'B'C'D'",
        "PYRAMID_SABCD" => "Hình chóp S.ABCD",
        "PYRAMID_SABC" => "Hình chóp S.ABC",
        "PRISM_ABC" => "Hình lăng trụ ABC.A'B'C'",
        "CYLINDER" => "Hình trụ",
        "CONE" => "Hình nón",
        "SPHERE" => "Hình cầu (S)",
        _ => "Hình không gian 3D",
    }
}

fn normalize_label(raw: &str) -> String {
    raw.trim()
        .trim_matches(|c| c == '(' || c == ')' || c == '[' || c == ']')
        .replace('’', "'")
        .replace('‘', "'")
        .replace('`', "'")
        .to_ascii_uppercase()
}

fn parse_cross_section_color(raw: &str) -> (&'static str, [u8; 4]) {
    let folded = raw.trim().to_lowercase();
    if folded.contains("xanh lá")
        || folded.contains("xanh la")
        || folded.contains("lục")
        || folded.contains("luc")
        || folded == "green"
    {
        ("green", [34, 197, 94, 132])
    } else if folded.contains("xanh") || folded == "blue" || folded == "cyan" {
        ("blue", [56, 189, 248, 132])
    } else if folded.contains("đỏ") || folded == "do" || folded == "red" {
        ("red", [244, 63, 94, 132])
    } else if folded.contains("cam") || folded == "orange" {
        ("orange", [251, 146, 60, 136])
    } else if folded.contains("tím") || folded == "tim" || folded == "purple" {
        ("purple", [192, 132, 252, 132])
    } else {
        ("yellow", [250, 204, 21, 132])
    }
}

fn parse_two_point_pair(token: &str) -> Option<(String, String)> {
    let norm = normalize_label(token).replace(' ', "");
    let chars: Vec<char> = norm.chars().collect();
    let mut pts: Vec<String> = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_ascii_alphabetic() {
            let mut label = String::new();
            label.push(chars[i]);
            if i + 1 < chars.len() && chars[i + 1] == '\'' {
                label.push('\'');
                i += 1;
            }
            pts.push(label);
        }
        i += 1;
    }
    if pts.len() >= 2 {
        Some((pts[0].clone(), pts[1].clone()))
    } else {
        None
    }
}

fn parse_three_point_triplet(token: &str) -> Option<(String, String, String)> {
    let norm = normalize_label(token).replace(' ', "");
    let chars: Vec<char> = norm.chars().collect();
    let mut pts: Vec<String> = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_ascii_alphabetic() {
            let mut label = String::new();
            label.push(chars[i]);
            if i + 1 < chars.len() && chars[i + 1] == '\'' {
                label.push('\'');
                i += 1;
            }
            pts.push(label);
        }
        i += 1;
    }
    if pts.len() >= 3 {
        Some((pts[0].clone(), pts[1].clone(), pts[2].clone()))
    } else {
        None
    }
}

fn build_faces_and_edges(
    vertices: &[Vertex3D],
    raw_faces: &[Vec<usize>],
) -> (Vec<Face3D>, Vec<SolidEdge>) {
    let mut centroid = Vec3::ZERO;
    if !vertices.is_empty() {
        for v in vertices {
            centroid += v.pos;
        }
        centroid /= vertices.len() as f32;
    }

    let mut faces: Vec<Face3D> = Vec::with_capacity(raw_faces.len());
    for rf in raw_faces {
        if rf.len() < 3 || rf.iter().any(|&idx| idx >= vertices.len()) {
            continue;
        }
        let mut fc = Vec3::ZERO;
        for &idx in rf {
            if let Some(vtx) = vertices.get(idx) {
                fc += vtx.pos;
            }
        }
        fc /= rf.len() as f32;
        let (Some(vt0), Some(vt1), Some(vt2)) = (
            vertices.get(rf[0]),
            vertices.get(rf[1]),
            vertices.get(rf[2]),
        ) else {
            continue;
        };
        let v0 = vt0.pos;
        let v1 = vt1.pos;
        let v2 = vt2.pos;
        let mut n = (v1 - v0).cross(v2 - v0);
        if !n.is_finite() || n.length_squared() < 1e-9 {
            continue;
        }
        n = n.normalize();
        let mut ordered = rf.clone();
        // Guarantee outward-pointing normal relative to convex solid centroid
        if n.dot(fc - centroid) < 0.0 {
            n = -n;
            ordered.reverse();
        }
        faces.push(Face3D {
            vertex_indices: ordered,
            normal: n,
            center: fc,
        });
    }

    let mut edge_map: HashMap<(usize, usize), usize> = HashMap::new();
    let mut edges: Vec<SolidEdge> = Vec::new();
    for (f_idx, face) in faces.iter().enumerate() {
        let m = face.vertex_indices.len();
        for i in 0..m {
            let a = face.vertex_indices[i];
            let b = face.vertex_indices[(i + 1) % m];
            let key = if a < b { (a, b) } else { (b, a) };
            if let Some(&e_idx) = edge_map.get(&key) {
                if !edges[e_idx].adj_faces.contains(&f_idx) {
                    edges[e_idx].adj_faces.push(f_idx);
                }
            } else {
                let e_idx = edges.len();
                edge_map.insert(key, e_idx);
                edges.push(SolidEdge {
                    a_idx: key.0,
                    b_idx: key.1,
                    adj_faces: vec![f_idx],
                    kind: "solid_edge".to_string(),
                    forced_visible: None,
                });
            }
        }
    }
    (faces, edges)
}

/// Ray-convex-face intersection test for internal segment occlusion:
/// Returns true if the ray from `origin` to `target` hits `face` strictly before `target`.
fn ray_occluded_by_face(
    origin: Vec3,
    target: Vec3,
    vertices: &[Vertex3D],
    face: &Face3D,
) -> bool {
    let dir = target - origin;
    let denom = face.normal.dot(dir);
    if denom.abs() < 1e-6 {
        return false;
    }
    let t = face.normal.dot(face.center - origin) / denom;
    if t <= 1e-4 || t >= 0.992 {
        return false;
    }
    let hit = origin + dir * t;
    let m = face.vertex_indices.len();
    for i in 0..m {
        let (Some(&ai), Some(&bi)) = (
            face.vertex_indices.get(i),
            face.vertex_indices.get((i + 1) % m),
        ) else {
            return false;
        };
        let (Some(va), Some(vb)) = (vertices.get(ai), vertices.get(bi)) else {
            return false;
        };
        let a = va.pos;
        let b = vb.pos;
        let edge = b - a;
        let to_hit = hit - a;
        // Outward face normal matches CCW winding
        if face.normal.dot(edge.cross(to_hit)) < -1e-4 {
            return false;
        }
    }
    true
}

#[pyclass]
pub struct RustGeometry3DScene {
    solid_kind: String,
    vertices: Vec<Vertex3D>,
    faces: Vec<Face3D>,
    edges: Vec<SolidEdge>,
    /// Optional separate mesh edges used for cross-section slicing on curved solids (CYLINDER/CONE)
    slice_edges: Vec<(Vec3, Vec3)>,
    custom_segments: Vec<CustomSegment>,
    planes: Vec<CuttingPlane>,
    cross_section_visible: bool,
    cross_section_color_name: String,
    cross_section_color_rgba: [u8; 4],
    sphere: Option<SphereOverlay>,
    camera_yaw_deg: f32,
    camera_pitch_deg: f32,
    camera_zoom: f32,
    auto_yaw_speed: f32,
    auto_pitch_speed: f32,
}

impl RustGeometry3DScene {
    pub fn new_inner() -> Self {
        let mut scene = Self {
            solid_kind: "PYRAMID_SABCD".to_string(),
            vertices: Vec::new(),
            faces: Vec::new(),
            edges: Vec::new(),
            slice_edges: Vec::new(),
            custom_segments: Vec::new(),
            planes: Vec::new(),
            cross_section_visible: true,
            cross_section_color_name: "yellow".to_string(),
            cross_section_color_rgba: [250, 204, 21, 132],
            sphere: None,
            camera_yaw_deg: 28.0,
            camera_pitch_deg: 20.0,
            camera_zoom: 1.0,
            auto_yaw_speed: 0.0,
            auto_pitch_speed: 0.0,
        };
        let _ = scene.set_solid_inner("PYRAMID_SABCD");
        scene
    }

    fn find_vertex_idx(&self, name: &str) -> Option<usize> {
        let target = normalize_label(name);
        self.vertices
            .iter()
            .position(|v| normalize_label(&v.label) == target)
    }

    fn find_vertex_pos(&self, name: &str) -> Option<Vec3> {
        self.find_vertex_idx(name)
            .and_then(|i| self.vertices.get(i).map(|v| v.pos))
    }

    fn upsert_special_vertex(&mut self, name: &str, pos: Vec3) -> (f32, f32, f32) {
        let safe_pos = if pos.is_finite() { pos } else { Vec3::ZERO };
        let label = normalize_label(name);
        if let Some(idx) = self.find_vertex_idx(&label) {
            if let Some(vtx) = self.vertices.get_mut(idx) {
                vtx.pos = safe_pos;
                vtx.is_special = true;
                vtx.visible_label = true;
            }
        } else {
            self.vertices.push(Vertex3D {
                label,
                pos: safe_pos,
                is_special: true,
                visible_label: true,
            });
        }
        (safe_pos.x, safe_pos.y, safe_pos.z)
    }

    pub fn set_solid_inner(&mut self, kind: &str) -> Result<String, String> {
        let canon = canonical_solid_kind(kind)
            .ok_or_else(|| format!("Không nhận diện được hình khối 3D: '{}'", kind))?;
        self.solid_kind = canon.to_string();
        self.vertices.clear();
        self.faces.clear();
        self.edges.clear();
        self.slice_edges.clear();
        self.custom_segments.clear();
        // Keep generic plane (P) if present, drop 3-point planes tied to previous solid's vertices
        self.planes.retain(|p| p.name.eq_ignore_ascii_case("P"));

        let mk_v = |label: &str, x: f32, y: f32, z: f32| Vertex3D {
            label: label.to_string(),
            pos: Vec3::new(x, y, z),
            is_special: false,
            visible_label: true,
        };

        match canon {
            "PYRAMID_SABCD" => {
                self.vertices = vec![
                    mk_v("A", -1.1, -0.9, -0.9),
                    mk_v("B", -1.1, -0.9, 0.9),
                    mk_v("C", 1.1, -0.9, 0.9),
                    mk_v("D", 1.1, -0.9, -0.9),
                    mk_v("S", 0.0, 1.35, 0.0),
                ];
                let raw_faces = vec![
                    vec![0, 3, 2, 1], // Base ABCD
                    vec![0, 1, 4],    // SAB
                    vec![1, 2, 4],    // SBC
                    vec![2, 3, 4],    // SCD
                    vec![3, 0, 4],    // SDA
                ];
                let (f, e) = build_faces_and_edges(&self.vertices, &raw_faces);
                self.faces = f;
                self.edges = e;
            }
            "PYRAMID_SABC" => {
                self.vertices = vec![
                    mk_v("A", -1.15, -0.9, -0.75),
                    mk_v("B", -0.25, -0.9, 1.15),
                    mk_v("C", 1.25, -0.9, -0.45),
                    mk_v("S", 0.0, 1.35, 0.0),
                ];
                let raw_faces = vec![
                    vec![0, 2, 1], // ABC
                    vec![0, 1, 3], // SAB
                    vec![1, 2, 3], // SBC
                    vec![2, 0, 3], // SCA
                ];
                let (f, e) = build_faces_and_edges(&self.vertices, &raw_faces);
                self.faces = f;
                self.edges = e;
            }
            "BOX" | "CUBE" => {
                let (hx, hy, hz) = if canon == "CUBE" {
                    (1.0_f32, 1.0_f32, 1.0_f32)
                } else {
                    (1.25_f32, 0.85_f32, 0.82_f32)
                };
                self.vertices = vec![
                    mk_v("A", -hx, -hy, -hz),
                    mk_v("B", -hx, -hy, hz),
                    mk_v("C", hx, -hy, hz),
                    mk_v("D", hx, -hy, -hz),
                    mk_v("A'", -hx, hy, -hz),
                    mk_v("B'", -hx, hy, hz),
                    mk_v("C'", hx, hy, hz),
                    mk_v("D'", hx, hy, -hz),
                ];
                let raw_faces = vec![
                    vec![0, 3, 2, 1], // Bottom ABCD
                    vec![4, 5, 6, 7], // Top A'B'C'D'
                    vec![0, 1, 5, 4], // Left ABB'A'
                    vec![1, 2, 6, 5], // Front BCC'B'
                    vec![2, 3, 7, 6], // Right CDD'C'
                    vec![3, 0, 4, 7], // Back DAA'D'
                ];
                let (f, e) = build_faces_and_edges(&self.vertices, &raw_faces);
                self.faces = f;
                self.edges = e;
            }
            "PRISM_ABC" => {
                self.vertices = vec![
                    mk_v("A", -1.1, -0.95, -0.7),
                    mk_v("B", -0.2, -0.95, 1.1),
                    mk_v("C", 1.2, -0.95, -0.4),
                    mk_v("A'", -1.1, 0.95, -0.7),
                    mk_v("B'", -0.2, 0.95, 1.1),
                    mk_v("C'", 1.2, 0.95, -0.4),
                ];
                let raw_faces = vec![
                    vec![0, 2, 1],    // Bottom ABC
                    vec![3, 4, 5],    // Top A'B'C'
                    vec![0, 1, 4, 3], // ABB'A'
                    vec![1, 2, 5, 4], // BCC'B'
                    vec![2, 0, 3, 5], // CAA'C'
                ];
                let (f, e) = build_faces_and_edges(&self.vertices, &raw_faces);
                self.faces = f;
                self.edges = e;
            }
            "CYLINDER" => {
                let r = 1.0_f32;
                let hy = 1.05_f32;
                self.vertices = vec![mk_v("O", 0.0, -hy, 0.0), mk_v("O'", 0.0, hy, 0.0)];
                self.edges.push(SolidEdge {
                    a_idx: 0,
                    b_idx: 1,
                    adj_faces: Vec::new(),
                    kind: "axis".to_string(),
                    forced_visible: Some(false),
                });
                let segs = 28usize;
                for i in 0..segs {
                    let a0 = TAU * (i as f32) / (segs as f32);
                    let a1 = TAU * (((i + 1) % segs) as f32) / (segs as f32);
                    let b0 = Vec3::new(r * a0.cos(), -hy, r * a0.sin());
                    let b1 = Vec3::new(r * a1.cos(), -hy, r * a1.sin());
                    let t0 = Vec3::new(r * a0.cos(), hy, r * a0.sin());
                    let t1 = Vec3::new(r * a1.cos(), hy, r * a1.sin());
                    self.slice_edges.push((b0, b1));
                    self.slice_edges.push((t0, t1));
                    self.slice_edges.push((b0, t0));
                }
            }
            "CONE" => {
                let r = 1.1_f32;
                let by = -0.95_f32;
                let sy = 1.25_f32;
                self.vertices = vec![mk_v("O", 0.0, by, 0.0), mk_v("S", 0.0, sy, 0.0)];
                self.edges.push(SolidEdge {
                    a_idx: 0,
                    b_idx: 1,
                    adj_faces: Vec::new(),
                    kind: "axis".to_string(),
                    forced_visible: Some(false),
                });
                let apex = Vec3::new(0.0, sy, 0.0);
                let segs = 28usize;
                for i in 0..segs {
                    let a0 = TAU * (i as f32) / (segs as f32);
                    let a1 = TAU * (((i + 1) % segs) as f32) / (segs as f32);
                    let b0 = Vec3::new(r * a0.cos(), by, r * a0.sin());
                    let b1 = Vec3::new(r * a1.cos(), by, r * a1.sin());
                    self.slice_edges.push((b0, b1));
                    self.slice_edges.push((b0, apex));
                }
            }
            "SPHERE" => {
                self.vertices = vec![mk_v("O", 0.0, 0.0, 0.0)];
                self.sphere = Some(SphereOverlay {
                    center: Vec3::ZERO,
                    radius: 1.2,
                });
            }
            _ => {}
        }

        Ok(self.solid_kind.clone())
    }

    pub fn cycle_solid_inner(&mut self) -> String {
        let idx = SOLID_CYCLE_ORDER
            .iter()
            .position(|&k| k == self.solid_kind.as_str())
            .unwrap_or(0);
        let next = SOLID_CYCLE_ORDER[(idx + 1) % SOLID_CYCLE_ORDER.len()];
        let _ = self.set_solid_inner(next);
        self.solid_kind.clone()
    }

    pub fn add_sphere_inner(&mut self, radius: f32) {
        let r = if radius.is_finite() {
            radius.clamp(0.25, 3.0)
        } else {
            1.15
        };
        if let Some(ref mut sp) = self.sphere {
            sp.radius = r;
        } else {
            self.sphere = Some(SphereOverlay {
                center: Vec3::ZERO,
                radius: r,
            });
        }
    }

    pub fn remove_sphere_inner(&mut self) {
        self.sphere = None;
    }

    pub fn scale_sphere_inner(&mut self, factor: f32) {
        if !factor.is_finite() || factor <= 0.05 {
            return;
        }
        if let Some(ref mut sp) = self.sphere {
            sp.radius = (sp.radius * factor).clamp(0.25, 3.0);
        }
    }

    pub fn move_sphere_inner(&mut self, dir: &str, steps: usize) {
        let sp = match self.sphere {
            Some(ref mut s) => s,
            None => return,
        };
        let n = (steps.max(1) as f32) * 0.25;
        let d = dir.trim().to_ascii_uppercase();
        let delta = match d.as_str() {
            "LEFT" | "TRAI" => Vec3::new(-n, 0.0, 0.0),
            "RIGHT" | "PHAI" => Vec3::new(n, 0.0, 0.0),
            "UP" | "LEN" => Vec3::new(0.0, n, 0.0),
            "DOWN" | "XUONG" => Vec3::new(0.0, -n, 0.0),
            "FORWARD" | "TRUOC" => Vec3::new(0.0, 0.0, n),
            "BACK" | "SAU" => Vec3::new(0.0, 0.0, -n),
            _ => Vec3::ZERO,
        };
        sp.center += delta;
    }

    pub fn add_midpoint_inner(
        &mut self,
        name: &str,
        p1: &str,
        p2: &str,
    ) -> Result<(f32, f32, f32), String> {
        let v1 = self
            .find_vertex_pos(p1)
            .ok_or_else(|| format!("Không tìm thấy điểm '{}'", p1))?;
        let v2 = self
            .find_vertex_pos(p2)
            .ok_or_else(|| format!("Không tìm thấy điểm '{}'", p2))?;
        Ok(self.upsert_special_vertex(name, 0.5 * (v1 + v2)))
    }

    pub fn add_ratio_point_inner(
        &mut self,
        name: &str,
        p1: &str,
        p2: &str,
        ratio: f32,
    ) -> Result<(f32, f32, f32), String> {
        let v1 = self
            .find_vertex_pos(p1)
            .ok_or_else(|| format!("Không tìm thấy điểm '{}'", p1))?;
        let v2 = self
            .find_vertex_pos(p2)
            .ok_or_else(|| format!("Không tìm thấy điểm '{}'", p2))?;
        let t = if ratio.is_finite() {
            ratio.clamp(-2.0, 3.0)
        } else {
            0.5
        };
        Ok(self.upsert_special_vertex(name, v1.lerp(v2, t)))
    }

    pub fn add_centroid_inner(
        &mut self,
        name: &str,
        p1: &str,
        p2: &str,
        p3: &str,
    ) -> Result<(f32, f32, f32), String> {
        let v1 = self
            .find_vertex_pos(p1)
            .ok_or_else(|| format!("Không tìm thấy điểm '{}'", p1))?;
        let v2 = self
            .find_vertex_pos(p2)
            .ok_or_else(|| format!("Không tìm thấy điểm '{}'", p2))?;
        let v3 = self
            .find_vertex_pos(p3)
            .ok_or_else(|| format!("Không tìm thấy điểm '{}'", p3))?;
        Ok(self.upsert_special_vertex(name, (v1 + v2 + v3) / 3.0))
    }

    pub fn connect_segment_inner(&mut self, p1: &str, p2: &str) -> Result<bool, String> {
        let l1 = normalize_label(p1);
        let l2 = normalize_label(p2);
        if self.find_vertex_idx(&l1).is_none() {
            return Err(format!("Không tìm thấy điểm '{}'", p1));
        }
        if self.find_vertex_idx(&l2).is_none() {
            return Err(format!("Không tìm thấy điểm '{}'", p2));
        }
        if l1 == l2 {
            return Ok(false);
        }
        let exists = self.custom_segments.iter().any(|s| {
            s.kind == "custom_segment"
                && ((s.a_label == l1 && s.b_label == l2) || (s.a_label == l2 && s.b_label == l1))
        });
        if !exists {
            self.custom_segments.push(CustomSegment {
                a_label: l1,
                b_label: l2,
                kind: "custom_segment".to_string(),
                extend_start: 0.0,
                extend_end: 0.0,
            });
        }
        Ok(true)
    }

    pub fn add_infinite_line_inner(&mut self, p1: &str, p2: &str) -> Result<bool, String> {
        let l1 = normalize_label(p1);
        let l2 = normalize_label(p2);
        if self.find_vertex_idx(&l1).is_none() {
            return Err(format!("Không tìm thấy điểm '{}'", p1));
        }
        if self.find_vertex_idx(&l2).is_none() {
            return Err(format!("Không tìm thấy điểm '{}'", p2));
        }
        if l1 == l2 {
            return Ok(false);
        }
        self.custom_segments.retain(|s| {
            !(s.kind == "infinite_line"
                && ((s.a_label == l1 && s.b_label == l2) || (s.a_label == l2 && s.b_label == l1)))
        });
        self.custom_segments.push(CustomSegment {
            a_label: l1,
            b_label: l2,
            kind: "infinite_line".to_string(),
            extend_start: 2.2,
            extend_end: 2.2,
        });
        Ok(true)
    }

    pub fn extend_edge_inner(&mut self, p1: &str, p2: &str, factor: f32) -> Result<bool, String> {
        let l1 = normalize_label(p1);
        let l2 = normalize_label(p2);
        if self.find_vertex_idx(&l1).is_none() {
            return Err(format!("Không tìm thấy điểm '{}'", p1));
        }
        if self.find_vertex_idx(&l2).is_none() {
            return Err(format!("Không tìm thấy điểm '{}'", p2));
        }
        if l1 == l2 {
            return Ok(false);
        }
        let ext = if factor.is_finite() {
            if factor > 1.0 {
                (factor - 1.0).clamp(0.2, 4.0)
            } else {
                factor.abs().clamp(0.25, 3.0)
            }
        } else {
            0.75
        };
        if let Some(seg) = self
            .custom_segments
            .iter_mut()
            .find(|s| s.kind == "extended_edge" && s.a_label == l1 && s.b_label == l2)
        {
            seg.extend_end = (seg.extend_end + ext).clamp(0.2, 5.0);
        } else {
            self.custom_segments.push(CustomSegment {
                a_label: l1,
                b_label: l2,
                kind: "extended_edge".to_string(),
                extend_start: 0.0,
                extend_end: ext,
            });
        }
        Ok(true)
    }

    pub fn remove_element_inner(&mut self, target: &str) -> bool {
        let norm = normalize_label(target);
        if norm.is_empty() {
            return false;
        }
        if norm == "SPHERE" || norm == "MAT_CAU" || norm == "(S)" {
            if self.sphere.is_some() {
                self.sphere = None;
                return true;
            }
            return false;
        }
        // 1. Check cutting planes
        if let Some(pos) = self
            .planes
            .iter()
            .position(|p| normalize_label(&p.name) == norm)
        {
            self.planes.remove(pos);
            return true;
        }
        // 2. Check custom segments / lines / extensions (pair like "DM" or "MD")
        if let Some((a, b)) = parse_two_point_pair(&norm) {
            let before = self.custom_segments.len();
            self.custom_segments.retain(|s| {
                !((s.a_label == a && s.b_label == b) || (s.a_label == b && s.b_label == a))
            });
            if self.custom_segments.len() < before {
                return true;
            }
        }
        // 3. Check special vertices (never delete primary solid vertices)
        if let Some(idx) = self
            .vertices
            .iter()
            .position(|v| v.is_special && normalize_label(&v.label) == norm)
        {
            let lbl = self.vertices[idx].label.clone();
            self.vertices.remove(idx);
            self.custom_segments
                .retain(|s| s.a_label != lbl && s.b_label != lbl);
            return true;
        }
        false
    }

    pub fn add_default_plane_inner(&mut self, name: &str) {
        let pname = {
            let n = normalize_label(name);
            if n.is_empty() {
                "P".to_string()
            } else {
                n
            }
        };
        self.planes.retain(|p| normalize_label(&p.name) != pname);
        self.planes.push(CuttingPlane::from_normal_and_center(
            pname,
            Vec3::Y,
            Vec3::new(0.0, 0.0, 0.0),
            2.15,
        ));
    }

    pub fn set_plane_from_points_inner(
        &mut self,
        name: &str,
        p1: &str,
        p2: &str,
        p3: &str,
    ) -> Result<bool, String> {
        let v1 = self
            .find_vertex_pos(p1)
            .ok_or_else(|| format!("Không tìm thấy điểm '{}'", p1))?;
        let v2 = self
            .find_vertex_pos(p2)
            .ok_or_else(|| format!("Không tìm thấy điểm '{}'", p2))?;
        let v3 = self
            .find_vertex_pos(p3)
            .ok_or_else(|| format!("Không tìm thấy điểm '{}'", p3))?;
        let cross = (v2 - v1).cross(v3 - v1);
        if cross.length_squared() < 1e-6 {
            return Err("Ba điểm thẳng hàng, không xác định được mặt phẳng duy nhất.".to_string());
        }
        let pname = {
            let n = normalize_label(name);
            if n.is_empty() {
                format!(
                    "{}{}{}",
                    normalize_label(p1),
                    normalize_label(p2),
                    normalize_label(p3)
                )
            } else {
                n
            }
        };
        let center = (v1 + v2 + v3) / 3.0;
        self.planes.retain(|p| normalize_label(&p.name) != pname);
        self.planes.push(CuttingPlane::from_normal_and_center(
            pname,
            cross.normalize(),
            center,
            2.25,
        ));
        Ok(true)
    }

    pub fn remove_plane_inner(&mut self, name: &str) -> bool {
        let target = normalize_label(name);
        let before = self.planes.len();
        self.planes.retain(|p| normalize_label(&p.name) != target);
        self.planes.len() < before
    }

    fn find_plane_mut(&mut self, name: &str) -> Option<&mut CuttingPlane> {
        let target = normalize_label(name);
        if let Some(idx) = self
            .planes
            .iter()
            .position(|p| normalize_label(&p.name) == target)
        {
            return self.planes.get_mut(idx);
        }
        // If caller asked for default "P" or "" and another active plane exists, operate on latest
        if target.is_empty() || target == "P" {
            return self.planes.last_mut();
        }
        None
    }

    pub fn translate_plane_inner(&mut self, name: &str, dir: &str, step: f32) -> bool {
        let s = if step.is_finite() {
            step.abs().clamp(0.02, 2.0)
        } else {
            0.25
        };
        let plane = match self.find_plane_mut(name) {
            Some(p) => p,
            None => return false,
        };
        let d = dir.trim().to_ascii_uppercase();
        let delta = match d.as_str() {
            "UP" | "LEN" => Vec3::new(0.0, s, 0.0),
            "DOWN" | "XUONG" => Vec3::new(0.0, -s, 0.0),
            "LEFT" | "TRAI" => Vec3::new(-s, 0.0, 0.0),
            "RIGHT" | "PHAI" => Vec3::new(s, 0.0, 0.0),
            _ => return false,
        };
        plane.center += delta;
        plane.d = -plane.normal.dot(plane.center);
        true
    }

    pub fn tilt_plane_inner(&mut self, name: &str, pitch_deg: f32, roll_deg: f32) -> bool {
        let plane = match self.find_plane_mut(name) {
            Some(p) => p,
            None => return false,
        };
        let p_rad = if pitch_deg.is_finite() {
            pitch_deg.to_radians()
        } else {
            0.0
        };
        let r_rad = if roll_deg.is_finite() {
            roll_deg.to_radians()
        } else {
            0.0
        };
        let rot = Quat::from_rotation_x(p_rad) * Quat::from_rotation_z(r_rad);
        let rotated = rot * plane.normal;
        plane.normal = if rotated.is_finite() && rotated.length_squared() >= 1e-9 {
            rotated.normalize()
        } else {
            Vec3::Y
        };
        let d = -plane.normal.dot(plane.center);
        plane.d = if d.is_finite() { d } else { 0.0 };
        true
    }

    pub fn set_cross_section_visible_inner(&mut self, visible: bool) {
        self.cross_section_visible = visible;
    }

    pub fn set_cross_section_color_inner(&mut self, color: &str) {
        let (cname, rgba) = parse_cross_section_color(color);
        self.cross_section_color_name = cname.to_string();
        self.cross_section_color_rgba = rgba;
        self.cross_section_visible = true;
    }

    pub fn rotate_camera_inner(&mut self, dyaw_deg: f32, dpitch_deg: f32) {
        if dyaw_deg.is_finite() {
            self.camera_yaw_deg = (self.camera_yaw_deg + dyaw_deg) % 360.0;
        }
        if dpitch_deg.is_finite() {
            self.camera_pitch_deg = (self.camera_pitch_deg + dpitch_deg).clamp(-82.0, 82.0);
        }
    }

    pub fn set_auto_rotate_inner(&mut self, yaw_speed: f32, pitch_speed: f32) {
        self.auto_yaw_speed = if yaw_speed.is_finite() {
            yaw_speed.clamp(-180.0, 180.0)
        } else {
            0.0
        };
        self.auto_pitch_speed = if pitch_speed.is_finite() {
            pitch_speed.clamp(-120.0, 120.0)
        } else {
            0.0
        };
    }

    pub fn stop_motion_inner(&mut self) {
        self.auto_yaw_speed = 0.0;
        self.auto_pitch_speed = 0.0;
    }

    /// Returns `(yaw_deg, pitch_deg, zoom, auto_yaw_speed, auto_pitch_speed)`.
    pub fn camera_state_inner(&self) -> (f32, f32, f32, f32, f32) {
        (
            self.camera_yaw_deg,
            self.camera_pitch_deg,
            self.camera_zoom,
            self.auto_yaw_speed,
            self.auto_pitch_speed,
        )
    }

    pub fn zoom_camera_inner(&mut self, factor: f32) {
        if factor.is_finite() && factor > 0.05 {
            self.camera_zoom = (self.camera_zoom * factor).clamp(0.35, 3.2);
        }
    }

    pub fn step_animation_inner(&mut self, dt_sec: f32) {
        let dt = if dt_sec.is_finite() && dt_sec > 0.0 {
            dt_sec.clamp(0.0, 0.25)
        } else {
            0.0
        };
        if dt > 0.0 {
            self.rotate_camera_inner(self.auto_yaw_speed * dt, self.auto_pitch_speed * dt);
        }
    }

    fn camera_matrices(&self, view_w: f32, view_h: f32) -> (Vec3, Mat4) {
        let yaw = self.camera_yaw_deg.to_radians();
        let pitch = self.camera_pitch_deg.to_radians().clamp(-1.45, 1.45);
        let dist = (6.2 / self.camera_zoom.clamp(0.35, 3.2)).clamp(1.9, 18.0);
        let cam_pos = Vec3::new(
            dist * pitch.cos() * yaw.sin(),
            dist * pitch.sin(),
            dist * pitch.cos() * yaw.cos(),
        );
        let aspect = (view_w / view_h.max(1.0)).clamp(0.25, 4.0);
        let view = Mat4::look_at_rh(cam_pos, Vec3::ZERO, Vec3::Y);
        let proj = Mat4::perspective_rh(38.0_f32.to_radians(), aspect, 0.1, 100.0);
        (cam_pos, proj * view)
    }

    #[inline]
    fn project_point(vp: Mat4, cam_pos: Vec3, p: Vec3, view_w: f32, view_h: f32) -> ([f32; 2], f32) {
        let safe_p = if p.is_finite() { p } else { Vec3::ZERO };
        let clip = vp * Vec4::new(safe_p.x, safe_p.y, safe_p.z, 1.0);
        let w_denom = if clip.w.is_finite() && clip.w.abs() >= 1e-4 {
            clip.w.abs()
        } else {
            1e-4
        };
        let inv_w = 1.0 / w_denom;
        let ndc_x = clip.x * inv_w;
        let ndc_y = clip.y * inv_w;
        let raw_sx = (ndc_x * 0.5 + 0.5) * view_w;
        let raw_sy = (0.5 - ndc_y * 0.5) * view_h;
        let sx = if raw_sx.is_finite() {
            raw_sx.clamp(-view_w * 4.0, view_w * 5.0)
        } else {
            view_w * 0.5
        };
        let sy = if raw_sy.is_finite() {
            raw_sy.clamp(-view_h * 4.0, view_h * 5.0)
        } else {
            view_h * 0.5
        };
        let raw_depth = (cam_pos - safe_p).length();
        let depth = if raw_depth.is_finite() { raw_depth } else { 6.2 };
        ([sx, sy], depth)
    }

    fn compute_plane_solid_intersection(&self, plane: &CuttingPlane) -> (Vec<Vec3>, f32) {
        let mut pts: Vec<Vec3> = Vec::new();
        let eps = 1e-5_f32;

        let mut push_unique = |cand: Vec3| {
            if cand.is_finite() && !pts.iter().any(|p| (*p - cand).length() < 1e-4) {
                pts.push(cand);
            }
        };

        let mut intersect_seg = |a: Vec3, b: Vec3| {
            let da = plane.normal.dot(a) + plane.d;
            let db = plane.normal.dot(b) + plane.d;
            if !da.is_finite() || !db.is_finite() {
                return;
            }
            if da.abs() <= eps {
                push_unique(a);
            }
            if db.abs() <= eps {
                push_unique(b);
            }
            if (da > eps && db < -eps) || (da < -eps && db > eps) {
                let denom = da - db;
                if denom.abs() >= 1e-9 {
                    let t = da / denom;
                    let hit = a + (b - a) * t;
                    push_unique(hit);
                }
            }
        };

        if !self.slice_edges.is_empty() {
            for &(a, b) in &self.slice_edges {
                intersect_seg(a, b);
            }
        } else {
            for e in &self.edges {
                if e.kind != "solid_edge" {
                    continue;
                }
                if let (Some(va), Some(vb)) = (self.vertices.get(e.a_idx), self.vertices.get(e.b_idx))
                {
                    intersect_seg(va.pos, vb.pos);
                }
            }
        }

        if pts.len() < 3 {
            return (Vec::new(), 0.0);
        }

        let mut centroid = Vec3::ZERO;
        for &p in &pts {
            centroid += p;
        }
        centroid /= pts.len() as f32;

        let (u, v) = plane.basis();
        pts.sort_by(|a, b| {
            let da = *a - centroid;
            let db = *b - centroid;
            let ang_a = da.dot(v).atan2(da.dot(u));
            let ang_b = db.dot(v).atan2(db.dot(u));
            ang_a
                .partial_cmp(&ang_b)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Compute exact 3D polygon area via planar shoelace in (u, v)
        let n = pts.len();
        let mut area2 = 0.0_f32;
        for i in 0..n {
            let p0 = pts[i] - centroid;
            let p1 = pts[(i + 1) % n] - centroid;
            let (x0, y0) = (p0.dot(u), p0.dot(v));
            let (x1, y1) = (p1.dot(u), p1.dot(v));
            area2 += x0 * y1 - x1 * y0;
        }
        let area = 0.5 * area2.abs();
        if area < 1e-5 {
            return (Vec::new(), 0.0);
        }
        (pts, area)
    }

    pub fn build_render_snapshot_inner(&self, view_w: f32, view_h: f32, dpi_scale: f32) -> String {
        let vw = if view_w.is_finite() && view_w > 1.0 {
            view_w
        } else {
            1280.0
        };
        let vh = if view_h.is_finite() && view_h > 1.0 {
            view_h
        } else {
            720.0
        };
        let dpi = if dpi_scale.is_finite() && dpi_scale > 0.1 {
            dpi_scale
        } else {
            1.0
        };

        let (cam_pos, vp) = self.camera_matrices(vw, vh);

        // 1. Project vertices
        let mut snap_vertices: Vec<SnapshotVertex> = Vec::with_capacity(self.vertices.len());
        let mut projected_v: Vec<[f32; 2]> = Vec::with_capacity(self.vertices.len());
        for v in &self.vertices {
            let (s2d, depth) = Self::project_point(vp, cam_pos, v.pos, vw, vh);
            projected_v.push(s2d);
            if v.visible_label {
                snap_vertices.push(SnapshotVertex {
                    label: v.label.clone(),
                    pos3d: [v.pos.x, v.pos.y, v.pos.z],
                    screen2d: s2d,
                    depth,
                    is_special: v.is_special,
                });
            }
        }

        // 2. Backface classification per solid face
        let face_front: Vec<bool> = self
            .faces
            .iter()
            .map(|f| (cam_pos - f.center).dot(f.normal) > 0.0)
            .collect();

        // 3. Solid edges with true hidden-line determination
        let mut snap_edges: Vec<SnapshotEdge> = Vec::with_capacity(self.edges.len() + 64);
        for e in &self.edges {
            let (Some(va), Some(vb), Some(&p1), Some(&p2)) = (
                self.vertices.get(e.a_idx),
                self.vertices.get(e.b_idx),
                projected_v.get(e.a_idx),
                projected_v.get(e.b_idx),
            ) else {
                continue;
            };
            let visible = if let Some(forced) = e.forced_visible {
                forced
            } else if e.adj_faces.is_empty() {
                true
            } else {
                e.adj_faces
                    .iter()
                    .any(|&fi| face_front.get(fi).copied().unwrap_or(false))
            };
            snap_edges.push(SnapshotEdge {
                a: va.label.clone(),
                b: vb.label.clone(),
                p1_2d: p1,
                p2_2d: p2,
                visible,
                kind: e.kind.clone(),
            });
        }

        // 3b. Curved solid silhouette & base rims for CYLINDER / CONE
        if self.solid_kind == "CYLINDER" || self.solid_kind == "CONE" {
            let segs = 36usize;
            let cam_horiz = Vec3::new(cam_pos.x, 0.0, cam_pos.z);
            let view_dir = if cam_horiz.is_finite() && cam_horiz.length_squared() >= 1e-9 {
                cam_horiz.normalize()
            } else {
                Vec3::Z
            };
            let cross_tan = Vec3::Y.cross(view_dir);
            let tangent = if cross_tan.is_finite() && cross_tan.length_squared() >= 1e-9 {
                cross_tan.normalize()
            } else {
                Vec3::X
            };

            if self.solid_kind == "CYLINDER" {
                let r = 1.0_f32;
                let hy = 1.05_f32;
                let top_front = cam_pos.y > hy;
                let bot_front = cam_pos.y < -hy;
                for i in 0..segs {
                    let a0 = TAU * (i as f32) / (segs as f32);
                    let a1 = TAU * (((i + 1) % segs) as f32) / (segs as f32);
                    let mid_n = Vec3::new((0.5 * (a0 + a1)).cos(), 0.0, (0.5 * (a0 + a1)).sin());
                    let front_arc = mid_n.dot(view_dir) >= 0.0;

                    let b0 = Vec3::new(r * a0.cos(), -hy, r * a0.sin());
                    let b1 = Vec3::new(r * a1.cos(), -hy, r * a1.sin());
                    let (bp0, _) = Self::project_point(vp, cam_pos, b0, vw, vh);
                    let (bp1, _) = Self::project_point(vp, cam_pos, b1, vw, vh);
                    snap_edges.push(SnapshotEdge {
                        a: String::new(),
                        b: String::new(),
                        p1_2d: bp0,
                        p2_2d: bp1,
                        visible: bot_front || front_arc,
                        kind: "solid_edge".to_string(),
                    });

                    let t0 = Vec3::new(r * a0.cos(), hy, r * a0.sin());
                    let t1 = Vec3::new(r * a1.cos(), hy, r * a1.sin());
                    let (tp0, _) = Self::project_point(vp, cam_pos, t0, vw, vh);
                    let (tp1, _) = Self::project_point(vp, cam_pos, t1, vw, vh);
                    snap_edges.push(SnapshotEdge {
                        a: String::new(),
                        b: String::new(),
                        p1_2d: tp0,
                        p2_2d: tp1,
                        visible: top_front || front_arc,
                        kind: "solid_edge".to_string(),
                    });
                }
                for sign in [-1.0_f32, 1.0_f32] {
                    let b = tangent * (sign * r) + Vec3::new(0.0, -hy, 0.0);
                    let t = tangent * (sign * r) + Vec3::new(0.0, hy, 0.0);
                    let (p1, _) = Self::project_point(vp, cam_pos, b, vw, vh);
                    let (p2, _) = Self::project_point(vp, cam_pos, t, vw, vh);
                    snap_edges.push(SnapshotEdge {
                        a: String::new(),
                        b: String::new(),
                        p1_2d: p1,
                        p2_2d: p2,
                        visible: true,
                        kind: "solid_edge".to_string(),
                    });
                }
            } else {
                // CONE
                let r = 1.1_f32;
                let by = -0.95_f32;
                let apex = Vec3::new(0.0, 1.25, 0.0);
                let bot_front = cam_pos.y < by;
                for i in 0..segs {
                    let a0 = TAU * (i as f32) / (segs as f32);
                    let a1 = TAU * (((i + 1) % segs) as f32) / (segs as f32);
                    let mid_n = Vec3::new((0.5 * (a0 + a1)).cos(), 0.0, (0.5 * (a0 + a1)).sin());
                    let front_arc = mid_n.dot(view_dir) >= 0.0;
                    let b0 = Vec3::new(r * a0.cos(), by, r * a0.sin());
                    let b1 = Vec3::new(r * a1.cos(), by, r * a1.sin());
                    let (bp0, _) = Self::project_point(vp, cam_pos, b0, vw, vh);
                    let (bp1, _) = Self::project_point(vp, cam_pos, b1, vw, vh);
                    snap_edges.push(SnapshotEdge {
                        a: String::new(),
                        b: String::new(),
                        p1_2d: bp0,
                        p2_2d: bp1,
                        visible: bot_front || front_arc,
                        kind: "solid_edge".to_string(),
                    });
                }
                for sign in [-1.0_f32, 1.0_f32] {
                    let b = tangent * (sign * r) + Vec3::new(0.0, by, 0.0);
                    let (p1, _) = Self::project_point(vp, cam_pos, b, vw, vh);
                    let (p2, _) = Self::project_point(vp, cam_pos, apex, vw, vh);
                    snap_edges.push(SnapshotEdge {
                        a: String::new(),
                        b: "S".to_string(),
                        p1_2d: p1,
                        p2_2d: p2,
                        visible: true,
                        kind: "solid_edge".to_string(),
                    });
                }
            }
        }

        // 4. Custom construction segments, infinite lines, and extended edges
        //    with ray-face occlusion check for interior/hidden dashed segments!
        for seg in &self.custom_segments {
            if let (Some(pa), Some(pb)) = (
                self.find_vertex_pos(&seg.a_label),
                self.find_vertex_pos(&seg.b_label),
            ) {
                let ab = pb - pa;
                let dir = if ab.length_squared() > 1e-8 {
                    ab.normalize()
                } else {
                    continue;
                };
                let start3 = pa - dir * seg.extend_start;
                let end3 = pb + dir * seg.extend_end;
                let mid3 = 0.5 * (pa + pb);

                // Check if segment midpoint is occluded by any front-facing solid face
                let occluded = self
                    .faces
                    .iter()
                    .enumerate()
                    .any(|(fi, face)| {
                        face_front.get(fi).copied().unwrap_or(false)
                            && ray_occluded_by_face(cam_pos, mid3, &self.vertices, face)
                    });
                let (p1_2d, _) = Self::project_point(vp, cam_pos, start3, vw, vh);
                let (p2_2d, _) = Self::project_point(vp, cam_pos, end3, vw, vh);
                snap_edges.push(SnapshotEdge {
                    a: seg.a_label.clone(),
                    b: seg.b_label.clone(),
                    p1_2d,
                    p2_2d,
                    visible: !occluded,
                    kind: seg.kind.clone(),
                });
            }
        }

        // 5. Cutting planes & automatic cross-sections
        let mut snap_planes: Vec<SnapshotPlane> = Vec::with_capacity(self.planes.len());
        let mut snap_sections: Vec<SnapshotCrossSection> = Vec::new();
        let mut sphere_circles_2d: Vec<Vec<[f32; 2]>> = Vec::new();
        let mut sphere_circles_3d: Vec<Vec<[f32; 3]>> = Vec::new();

        for plane in &self.planes {
            let (u, v) = plane.basis();
            let he = plane.half_extent;
            let corners = [
                plane.center - u * he - v * he,
                plane.center + u * he - v * he,
                plane.center + u * he + v * he,
                plane.center - u * he + v * he,
            ];
            let quad2d: Vec<[f32; 2]> = corners
                .iter()
                .map(|&c| Self::project_point(vp, cam_pos, c, vw, vh).0)
                .collect();
            snap_planes.push(SnapshotPlane {
                name: plane.name.clone(),
                quad2d,
                normal3d: [plane.normal.x, plane.normal.y, plane.normal.z],
                d: plane.d,
            });

            if self.cross_section_visible {
                let (poly3d, area) = self.compute_plane_solid_intersection(plane);
                if poly3d.len() >= 3 {
                    let points2d: Vec<[f32; 2]> = poly3d
                        .iter()
                        .map(|&p| Self::project_point(vp, cam_pos, p, vw, vh).0)
                        .collect();
                    let points3d: Vec<[f32; 3]> = poly3d.iter().map(|p| [p.x, p.y, p.z]).collect();
                    snap_sections.push(SnapshotCrossSection {
                        plane_name: plane.name.clone(),
                        points2d,
                        points3d,
                        color_rgba: self.cross_section_color_rgba,
                        color_name: self.cross_section_color_name.clone(),
                        area,
                    });
                }
            }

            // Sphere-plane exact 64-point circle intersection
            if let Some(ref sp) = self.sphere {
                let signed_dist = plane.normal.dot(sp.center) + plane.d;
                if signed_dist.abs() < sp.radius - 1e-5 {
                    let c_center = sp.center - plane.normal * signed_dist;
                    let r_circle = (sp.radius * sp.radius - signed_dist * signed_dist).sqrt();
                    let mut c2d = Vec::with_capacity(64);
                    let mut c3d = Vec::with_capacity(64);
                    for k in 0..64usize {
                        let theta = TAU * (k as f32) / 64.0;
                        let pt = c_center + (u * theta.cos() + v * theta.sin()) * r_circle;
                        c2d.push(Self::project_point(vp, cam_pos, pt, vw, vh).0);
                        c3d.push([pt.x, pt.y, pt.z]);
                    }
                    if self.cross_section_visible && self.solid_kind == "SPHERE" {
                        snap_sections.push(SnapshotCrossSection {
                            plane_name: plane.name.clone(),
                            points2d: c2d.clone(),
                            points3d: c3d.clone(),
                            color_rgba: self.cross_section_color_rgba,
                            color_name: self.cross_section_color_name.clone(),
                            area: PI * r_circle * r_circle,
                        });
                    }
                    sphere_circles_2d.push(c2d);
                    sphere_circles_3d.push(c3d);
                }
            }
        }

        // 6. Sphere overlay projection (center, screen radius, 3D wireframe rings, intersections)
        let snap_sphere = self.sphere.as_ref().map(|sp| {
            let (center2d, _) = Self::project_point(vp, cam_pos, sp.center, vw, vh);
            let raw_to_cam = cam_pos - sp.center;
            let to_cam = if raw_to_cam.is_finite() && raw_to_cam.length_squared() >= 1e-9 {
                raw_to_cam.normalize()
            } else {
                Vec3::Z
            };
            let cross_r = if to_cam.y.abs() < 0.95 {
                Vec3::Y.cross(to_cam)
            } else {
                Vec3::X.cross(to_cam)
            };
            let right_dir = if cross_r.is_finite() && cross_r.length_squared() >= 1e-9 {
                cross_r.normalize()
            } else {
                Vec3::X
            };
            let (rim2d, _) =
                Self::project_point(vp, cam_pos, sp.center + right_dir * sp.radius, vw, vh);
            let raw_radius_px = (rim2d[0] - center2d[0]).hypot(rim2d[1] - center2d[1]);
            let radius_px = if raw_radius_px.is_finite() && raw_radius_px >= 1.0 {
                raw_radius_px
            } else {
                90.0
            };

            let mut rings: Vec<Vec<[f32; 2]>> = Vec::with_capacity(4);
            // Equator (XZ) + 2 orthogonal meridians (XY, YZ) + 2 latitude rings
            let ring_specs: [(Vec3, Vec3, f32, f32); 4] = [
                (Vec3::X, Vec3::Z, 0.0, sp.radius),
                (Vec3::X, Vec3::Y, 0.0, sp.radius),
                (Vec3::Z, Vec3::Y, 0.0, sp.radius),
                (Vec3::X, Vec3::Z, sp.radius * 0.5, sp.radius * 0.866_025_4),
            ];
            for (ax_u, ax_v, y_off, r_ring) in ring_specs {
                let mut ring = Vec::with_capacity(48);
                for k in 0..48usize {
                    let th = TAU * (k as f32) / 48.0;
                    let pt = sp.center
                        + Vec3::new(0.0, y_off, 0.0)
                        + (ax_u * th.cos() + ax_v * th.sin()) * r_ring;
                    ring.push(Self::project_point(vp, cam_pos, pt, vw, vh).0);
                }
                rings.push(ring);
            }

            SnapshotSphere {
                center3d: [sp.center.x, sp.center.y, sp.center.z],
                center2d,
                radius3d: sp.radius,
                radius_px,
                wireframe_rings2d: rings,
                circle_intersections2d: sphere_circles_2d,
                circle_intersections3d: sphere_circles_3d,
            }
        });

        let snapshot = RenderSnapshot {
            solid_kind: self.solid_kind.clone(),
            solid_label_vi: solid_label_vi(&self.solid_kind).to_string(),
            camera_yaw_deg: self.camera_yaw_deg,
            camera_pitch_deg: self.camera_pitch_deg,
            camera_zoom: self.camera_zoom,
            dpi_scale: dpi,
            vertices: snap_vertices,
            edges: snap_edges,
            planes: snap_planes,
            cross_sections: snap_sections,
            sphere: snap_sphere,
        };
        serde_json::to_string(&snapshot).unwrap_or_else(|_| "{}".to_string())
    }

    pub fn apply_command_json_inner(&mut self, cmd_json: &str) -> Result<String, String> {
        let env: CommandEnvelope = serde_json::from_str(cmd_json)
            .map_err(|e| format!("Lệnh JSON không hợp lệ: {}", e))?;
        let action = env.action.trim().to_ascii_uppercase();
        let params = &env.params;

        let p_str = |keys: &[&str]| -> Option<String> {
            for &k in keys {
                if let Some(s) = params.get(k).and_then(|v| v.as_str()) {
                    if !s.trim().is_empty() {
                        return Some(s.trim().to_string());
                    }
                }
            }
            None
        };
        let p_f32 = |keys: &[&str], default: f32| -> f32 {
            for &k in keys {
                if let Some(v) = params.get(k).and_then(|v| v.as_f64()) {
                    return v as f32;
                }
            }
            default
        };
        let p_usize = |keys: &[&str], default: usize| -> usize {
            for &k in keys {
                if let Some(v) = params.get(k).and_then(|v| v.as_u64()) {
                    return v as usize;
                }
            }
            default
        };
        let p_bool = |keys: &[&str], default: bool| -> bool {
            for &k in keys {
                if let Some(v) = params.get(k).and_then(|v| v.as_bool()) {
                    return v;
                }
            }
            default
        };

        let (ok, message_vi) = match action.as_str() {
            "SET_SOLID" => {
                let kind = p_str(&["kind", "solid"]).unwrap_or_else(|| "PYRAMID_SABCD".to_string());
                match self.set_solid_inner(&kind) {
                    Ok(canon) => (true, format!("Đã dựng {}.", solid_label_vi(&canon))),
                    Err(e) => (false, e),
                }
            }
            "CYCLE_SOLID" => {
                let canon = self.cycle_solid_inner();
                (true, format!("Đã chuyển sang {}.", solid_label_vi(&canon)))
            }
            "ADD_SPHERE" => {
                let r = p_f32(&["radius"], 1.15);
                self.add_sphere_inner(r);
                (true, "Đã thêm mặt cầu (S).".to_string())
            }
            "REMOVE_SPHERE" => {
                self.remove_sphere_inner();
                (true, "Đã ẩn mặt cầu (S).".to_string())
            }
            "SCALE_SPHERE" => {
                let f = p_f32(&["factor"], 1.0);
                self.scale_sphere_inner(f);
                let msg = if f < 1.0 {
                    "Đã thu nhỏ mặt cầu (S)."
                } else {
                    "Đã phóng to mặt cầu (S)."
                };
                (true, msg.to_string())
            }
            "MOVE_SPHERE" => {
                let dir = p_str(&["dir", "direction"]).unwrap_or_else(|| "RIGHT".to_string());
                let steps = p_usize(&["steps"], 1);
                self.move_sphere_inner(&dir, steps);
                (true, format!("Đã di chuyển mặt cầu ({} bước).", steps))
            }
            "ADD_PLANE" => {
                let name = p_str(&["name"]).unwrap_or_else(|| "P".to_string());
                self.add_default_plane_inner(&name);
                (true, format!("Đã thêm mặt phẳng ({}).", name))
            }
            "DEFINE_PLANE_3PTS" => {
                let name = p_str(&["name"]).unwrap_or_else(|| "MCD".to_string());
                let (p1, p2, p3) = if let (Some(a), Some(b), Some(c)) = (
                    p_str(&["p1"]),
                    p_str(&["p2"]),
                    p_str(&["p3"]),
                ) {
                    (a, b, c)
                } else if let Some(arr) = params.get("points").and_then(|v| v.as_array()) {
                    if let (Some(a0), Some(a1), Some(a2)) = (arr.first(), arr.get(1), arr.get(2)) {
                        (
                            a0.as_str().unwrap_or("M").to_string(),
                            a1.as_str().unwrap_or("C").to_string(),
                            a2.as_str().unwrap_or("D").to_string(),
                        )
                    } else {
                        ("M".to_string(), "C".to_string(), "D".to_string())
                    }
                } else if let Some(pts_str) = p_str(&["points"]).or_else(|| Some(name.clone())) {
                    parse_three_point_triplet(&pts_str).unwrap_or_else(|| {
                        ("M".to_string(), "C".to_string(), "D".to_string())
                    })
                } else {
                    ("M".to_string(), "C".to_string(), "D".to_string())
                };
                match self.set_plane_from_points_inner(&name, &p1, &p2, &p3) {
                    Ok(_) => (true, format!("Đã dựng mặt phẳng ({}{}{}).", p1, p2, p3)),
                    Err(e) => (false, e),
                }
            }
            "REMOVE_PLANE" => {
                let name = p_str(&["name"]).unwrap_or_else(|| "P".to_string());
                let removed = self.remove_plane_inner(&name);
                if removed {
                    (true, format!("Đã xóa mặt phẳng ({}).", name))
                } else {
                    (false, format!("Không tìm thấy mặt phẳng ({}).", name))
                }
            }
            "MOVE_PLANE" => {
                let name = p_str(&["name"]).unwrap_or_else(|| "P".to_string());
                let dir = p_str(&["dir", "direction"]).unwrap_or_else(|| "DOWN".to_string());
                let steps = p_usize(&["steps"], 1).max(1) as f32;
                let step = if params.get("step").is_some() {
                    p_f32(&["step"], 0.25)
                } else {
                    0.25 * steps
                };
                if self.planes.is_empty() {
                    self.add_default_plane_inner(&name);
                }
                let ok = self.translate_plane_inner(&name, &dir, step);
                (ok, format!("Đã dịch chuyển mặt phẳng ({}).", name))
            }
            "TILT_PLANE" => {
                let name = p_str(&["name"]).unwrap_or_else(|| "P".to_string());
                let pitch = p_f32(&["pitch_deg"], 15.0);
                let roll = p_f32(&["roll_deg"], 12.0);
                if self.planes.is_empty() {
                    self.add_default_plane_inner(&name);
                }
                let ok = self.tilt_plane_inner(&name, pitch, roll);
                (ok, format!("Đã nghiêng mặt phẳng ({}).", name))
            }
            "FILL_CROSS_SECTION" => {
                let visible = p_bool(&["visible"], true);
                if !visible {
                    self.set_cross_section_visible_inner(false);
                    (true, "Đã ẩn tô màu thiết diện.".to_string())
                } else {
                    if let Some(color) = p_str(&["color"]) {
                        self.set_cross_section_color_inner(&color);
                        (true, format!("Đã tô màu thiết diện ({}).", color))
                    } else {
                        self.set_cross_section_visible_inner(true);
                        (true, "Đã tô màu thiết diện.".to_string())
                    }
                }
            }
            "ADD_MIDPOINT" => {
                let name = p_str(&["name"]).unwrap_or_else(|| "M".to_string());
                let (p1, p2) = if let (Some(a), Some(b)) = (p_str(&["p1"]), p_str(&["p2"])) {
                    (a, b)
                } else if let Some(edge) = p_str(&["edge", "segment"]) {
                    parse_two_point_pair(&edge)
                        .unwrap_or_else(|| ("S".to_string(), "B".to_string()))
                } else {
                    ("S".to_string(), "B".to_string())
                };
                match self.add_midpoint_inner(&name, &p1, &p2) {
                    Ok(_) => (true, format!("Đã lấy {} là trung điểm {}{}.", name, p1, p2)),
                    Err(e) => (false, e),
                }
            }
            "ADD_RATIO_POINT" => {
                let name = p_str(&["name"]).unwrap_or_else(|| "N".to_string());
                let p1 = p_str(&["p1"]).unwrap_or_else(|| "S".to_string());
                let p2 = p_str(&["p2"]).unwrap_or_else(|| "A".to_string());
                let ratio = p_f32(&["ratio"], 0.5);
                match self.add_ratio_point_inner(&name, &p1, &p2, ratio) {
                    Ok(_) => (true, format!("Đã tạo điểm {} trên đoạn {}{}.", name, p1, p2)),
                    Err(e) => (false, e),
                }
            }
            "ADD_CENTROID" => {
                let name = p_str(&["name"]).unwrap_or_else(|| "G".to_string());
                let p1 = p_str(&["p1"]).unwrap_or_else(|| "A".to_string());
                let p2 = p_str(&["p2"]).unwrap_or_else(|| "B".to_string());
                let p3 = p_str(&["p3"]).unwrap_or_else(|| "C".to_string());
                match self.add_centroid_inner(&name, &p1, &p2, &p3) {
                    Ok(_) => (
                        true,
                        format!("Đã dựng trọng tâm {} của tam giác {}{}{}.", name, p1, p2, p3),
                    ),
                    Err(e) => (false, e),
                }
            }
            "CONNECT_SEGMENT" => {
                let (p1, p2) = if let (Some(a), Some(b)) = (p_str(&["p1"]), p_str(&["p2"])) {
                    (a, b)
                } else if let Some(seg) = p_str(&["segment", "edge"]) {
                    parse_two_point_pair(&seg)
                        .unwrap_or_else(|| ("M".to_string(), "D".to_string()))
                } else {
                    ("M".to_string(), "D".to_string())
                };
                match self.connect_segment_inner(&p1, &p2) {
                    Ok(_) => (true, format!("Đã nối đoạn thẳng {}{}.", p1, p2)),
                    Err(e) => (false, e),
                }
            }
            "ADD_INFINITE_LINE" => {
                let (p1, p2) = if let (Some(a), Some(b)) = (p_str(&["p1"]), p_str(&["p2"])) {
                    (a, b)
                } else if let Some(line) = p_str(&["line", "segment"]) {
                    parse_two_point_pair(&line)
                        .unwrap_or_else(|| ("D".to_string(), "M".to_string()))
                } else {
                    ("D".to_string(), "M".to_string())
                };
                match self.add_infinite_line_inner(&p1, &p2) {
                    Ok(_) => (true, format!("Đã dựng đường thẳng {}{}.", p1, p2)),
                    Err(e) => (false, e),
                }
            }
            "EXTEND_EDGE" => {
                let (p1, p2) = if let (Some(a), Some(b)) = (p_str(&["p1"]), p_str(&["p2"])) {
                    (a, b)
                } else if let Some(edge) = p_str(&["edge", "segment"]) {
                    parse_two_point_pair(&edge)
                        .unwrap_or_else(|| ("C".to_string(), "N".to_string()))
                } else {
                    ("C".to_string(), "N".to_string())
                };
                let factor = p_f32(&["factor"], 1.75);
                match self.extend_edge_inner(&p1, &p2, factor) {
                    Ok(_) => (true, format!("Đã kéo dài cạnh {}{}.", p1, p2)),
                    Err(e) => (false, e),
                }
            }
            "REMOVE_ELEMENT" => {
                let target = p_str(&["target", "name"]).unwrap_or_default();
                let removed = self.remove_element_inner(&target);
                if removed {
                    (true, format!("Đã xóa đối tượng {}.", target))
                } else {
                    (false, format!("Không tìm thấy đối tượng {}.", target))
                }
            }
            "ROTATE_VIEW" => {
                let dir = p_str(&["dir", "direction"]).unwrap_or_default().to_ascii_uppercase();
                let continuous = p_bool(&["continuous"], false);
                let yaw_mag = p_f32(&["angle_deg"], 22.0).abs();
                let pitch_mag = p_f32(&["angle_deg"], 15.0).abs();
                let (dyaw, dpitch) = match dir.as_str() {
                    "LEFT" => (-yaw_mag, 0.0),
                    "RIGHT" => (yaw_mag, 0.0),
                    "UP" => (0.0, pitch_mag),
                    "DOWN" => (0.0, -pitch_mag),
                    _ => (
                        p_f32(&["dyaw_deg"], 18.0),
                        p_f32(&["dpitch_deg"], 0.0),
                    ),
                };
                self.rotate_camera_inner(dyaw, dpitch);
                if continuous {
                    self.set_auto_rotate_inner(dyaw * 1.1, dpitch * 0.9);
                }
                (true, "Đã xoay góc nhìn 3D.".to_string())
            }
            "STOP_VIEW" => {
                self.stop_motion_inner();
                (true, "Đã dừng xoay hình 3D.".to_string())
            }
            "ZOOM_VIEW" => {
                let dir = p_str(&["dir", "direction"]).unwrap_or_default().to_ascii_uppercase();
                let factor = if dir == "OUT" {
                    p_f32(&["factor"], 0.8)
                } else if dir == "IN" {
                    p_f32(&["factor"], 1.25)
                } else {
                    p_f32(&["factor"], 1.2)
                };
                self.zoom_camera_inner(factor);
                let msg = if factor >= 1.0 {
                    "Đã phóng to hình 3D."
                } else {
                    "Đã thu nhỏ hình 3D."
                };
                (true, msg.to_string())
            }
            _ => (false, format!("Lệnh không hỗ trợ trên cảnh 3D: {}", action)),
        };

        let res = CommandResult {
            ok,
            message_vi,
            action,
        };
        serde_json::to_string(&res).map_err(|e| format!("Lỗi mã hóa kết quả JSON: {}", e))
    }
}

#[pymethods]
impl RustGeometry3DScene {
    #[new]
    fn new() -> Self {
        Self::new_inner()
    }

    fn set_solid(&mut self, kind: &str) -> PyResult<String> {
        catch_ffi_panic("RustGeometry3DScene::set_solid", || {
            self.set_solid_inner(kind).map_err(PyValueError::new_err)
        })
    }

    fn cycle_solid(&mut self) -> PyResult<String> {
        catch_ffi_panic("RustGeometry3DScene::cycle_solid", || {
            Ok(self.cycle_solid_inner())
        })
    }

    #[pyo3(signature = (radius = 1.15))]
    fn add_sphere(&mut self, radius: f32) -> PyResult<()> {
        catch_ffi_panic("RustGeometry3DScene::add_sphere", || {
            self.add_sphere_inner(radius);
            Ok(())
        })
    }

    fn remove_sphere(&mut self) -> PyResult<()> {
        catch_ffi_panic("RustGeometry3DScene::remove_sphere", || {
            self.remove_sphere_inner();
            Ok(())
        })
    }

    fn scale_sphere(&mut self, factor: f32) -> PyResult<()> {
        catch_ffi_panic("RustGeometry3DScene::scale_sphere", || {
            self.scale_sphere_inner(factor);
            Ok(())
        })
    }

    #[pyo3(signature = (dir, steps = 1))]
    fn move_sphere(&mut self, dir: &str, steps: usize) -> PyResult<()> {
        catch_ffi_panic("RustGeometry3DScene::move_sphere", || {
            self.move_sphere_inner(dir, steps);
            Ok(())
        })
    }

    fn add_midpoint(&mut self, name: &str, p1: &str, p2: &str) -> PyResult<(f32, f32, f32)> {
        catch_ffi_panic("RustGeometry3DScene::add_midpoint", || {
            self.add_midpoint_inner(name, p1, p2)
                .map_err(PyValueError::new_err)
        })
    }

    fn add_ratio_point(
        &mut self,
        name: &str,
        p1: &str,
        p2: &str,
        ratio: f32,
    ) -> PyResult<(f32, f32, f32)> {
        catch_ffi_panic("RustGeometry3DScene::add_ratio_point", || {
            self.add_ratio_point_inner(name, p1, p2, ratio)
                .map_err(PyValueError::new_err)
        })
    }

    fn add_centroid(
        &mut self,
        name: &str,
        p1: &str,
        p2: &str,
        p3: &str,
    ) -> PyResult<(f32, f32, f32)> {
        catch_ffi_panic("RustGeometry3DScene::add_centroid", || {
            self.add_centroid_inner(name, p1, p2, p3)
                .map_err(PyValueError::new_err)
        })
    }

    fn connect_segment(&mut self, p1: &str, p2: &str) -> PyResult<bool> {
        catch_ffi_panic("RustGeometry3DScene::connect_segment", || {
            self.connect_segment_inner(p1, p2)
                .map_err(PyValueError::new_err)
        })
    }

    fn add_infinite_line(&mut self, p1: &str, p2: &str) -> PyResult<bool> {
        catch_ffi_panic("RustGeometry3DScene::add_infinite_line", || {
            self.add_infinite_line_inner(p1, p2)
                .map_err(PyValueError::new_err)
        })
    }

    #[pyo3(signature = (p1, p2, factor = 1.75))]
    fn extend_edge(&mut self, p1: &str, p2: &str, factor: f32) -> PyResult<bool> {
        catch_ffi_panic("RustGeometry3DScene::extend_edge", || {
            self.extend_edge_inner(p1, p2, factor)
                .map_err(PyValueError::new_err)
        })
    }

    fn remove_element(&mut self, target: &str) -> PyResult<bool> {
        catch_ffi_panic("RustGeometry3DScene::remove_element", || {
            Ok(self.remove_element_inner(target))
        })
    }

    #[pyo3(signature = (name = "P"))]
    fn add_default_plane(&mut self, name: &str) -> PyResult<()> {
        catch_ffi_panic("RustGeometry3DScene::add_default_plane", || {
            self.add_default_plane_inner(name);
            Ok(())
        })
    }

    fn set_plane_from_points(
        &mut self,
        name: &str,
        p1: &str,
        p2: &str,
        p3: &str,
    ) -> PyResult<bool> {
        catch_ffi_panic("RustGeometry3DScene::set_plane_from_points", || {
            self.set_plane_from_points_inner(name, p1, p2, p3)
                .map_err(PyValueError::new_err)
        })
    }

    fn remove_plane(&mut self, name: &str) -> PyResult<bool> {
        catch_ffi_panic("RustGeometry3DScene::remove_plane", || {
            Ok(self.remove_plane_inner(name))
        })
    }

    #[pyo3(signature = (name, dir, step = 0.25))]
    fn translate_plane(&mut self, name: &str, dir: &str, step: f32) -> PyResult<bool> {
        catch_ffi_panic("RustGeometry3DScene::translate_plane", || {
            Ok(self.translate_plane_inner(name, dir, step))
        })
    }

    fn tilt_plane(&mut self, name: &str, pitch_deg: f32, roll_deg: f32) -> PyResult<bool> {
        catch_ffi_panic("RustGeometry3DScene::tilt_plane", || {
            Ok(self.tilt_plane_inner(name, pitch_deg, roll_deg))
        })
    }

    fn set_cross_section_visible(&mut self, visible: bool) -> PyResult<()> {
        catch_ffi_panic("RustGeometry3DScene::set_cross_section_visible", || {
            self.set_cross_section_visible_inner(visible);
            Ok(())
        })
    }

    fn set_cross_section_color(&mut self, color: &str) -> PyResult<()> {
        catch_ffi_panic("RustGeometry3DScene::set_cross_section_color", || {
            self.set_cross_section_color_inner(color);
            Ok(())
        })
    }

    fn rotate_camera(&mut self, dyaw_deg: f32, dpitch_deg: f32) -> PyResult<()> {
        catch_ffi_panic("RustGeometry3DScene::rotate_camera", || {
            self.rotate_camera_inner(dyaw_deg, dpitch_deg);
            Ok(())
        })
    }

    fn set_auto_rotate(&mut self, yaw_speed: f32, pitch_speed: f32) -> PyResult<()> {
        catch_ffi_panic("RustGeometry3DScene::set_auto_rotate", || {
            self.set_auto_rotate_inner(yaw_speed, pitch_speed);
            Ok(())
        })
    }

    fn stop_motion(&mut self) -> PyResult<()> {
        catch_ffi_panic("RustGeometry3DScene::stop_motion", || {
            self.stop_motion_inner();
            Ok(())
        })
    }

    fn zoom_camera(&mut self, factor: f32) -> PyResult<()> {
        catch_ffi_panic("RustGeometry3DScene::zoom_camera", || {
            self.zoom_camera_inner(factor);
            Ok(())
        })
    }

    fn step_animation(&mut self, dt_sec: f32) -> PyResult<()> {
        catch_ffi_panic("RustGeometry3DScene::step_animation", || {
            self.step_animation_inner(dt_sec);
            Ok(())
        })
    }

    fn get_camera_state(&self) -> (f32, f32, f32, f32, f32) {
        self.camera_state_inner()
    }

    #[getter]
    fn solid_kind(&self) -> String {
        self.solid_kind.clone()
    }

    #[pyo3(signature = (view_w, view_h, dpi_scale = 1.0))]
    fn build_render_snapshot(&self, view_w: f32, view_h: f32, dpi_scale: f32) -> PyResult<String> {
        catch_ffi_panic("RustGeometry3DScene::build_render_snapshot", || {
            Ok(self.build_render_snapshot_inner(view_w, view_h, dpi_scale))
        })
    }

    fn apply_command_json(&mut self, cmd_json: &str) -> PyResult<String> {
        catch_ffi_panic("RustGeometry3DScene::apply_command_json", || {
            self.apply_command_json_inner(cmd_json)
                .map_err(PyValueError::new_err)
        })
    }
}
