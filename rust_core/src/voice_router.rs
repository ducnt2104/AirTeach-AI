use crate::ffi_guard::catch_ffi_panic;
use pyo3::prelude::*;
use serde::Serialize;
use serde_json::{json, Value};
use std::time::Instant;

#[derive(Clone, Debug, Serialize)]
pub struct VoiceCommand {
    pub action: String,
    pub params: Value,
}

#[derive(Clone, Debug, Serialize)]
pub struct VoiceRouteOutput {
    pub decision: String, // "SILENT_DROP" | "INSTANT_EXEC" | "LLM_DECOMPOSE"
    pub reason: String,
    pub latency_us: u64,
    pub cleaned_text: String,
    pub commands: Vec<VoiceCommand>,
    pub fallback_commands: Vec<VoiceCommand>,
    pub feedback_vi: String,
}

/// Fold Vietnamese UTF-8 characters into lowercase ASCII for ultra-fast (<50us) deterministic matching.
pub fn fold_vietnamese_ascii(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        let mapped = match ch {
            'á' | 'à' | 'ả' | 'ã' | 'ạ' | 'ă' | 'ắ' | 'ằ' | 'ẳ' | 'ẵ' | 'ặ' | 'â' | 'ấ' | 'ầ'
            | 'ẩ' | 'ẫ' | 'ậ' | 'Á' | 'À' | 'Ả' | 'Ã' | 'Ạ' | 'Ă' | 'Ắ' | 'Ằ' | 'Ẳ' | 'Ẵ' | 'Ặ'
            | 'Â' | 'Ấ' | 'Ầ' | 'Ẩ' | 'Ẫ' | 'Ậ' => 'a',
            'đ' | 'Đ' => 'd',
            'é' | 'è' | 'ẻ' | 'ẽ' | 'ẹ' | 'ê' | 'ế' | 'ề' | 'ể' | 'ễ' | 'ệ' | 'É' | 'È' | 'Ẻ'
            | 'Ẽ' | 'Ẹ' | 'Ê' | 'Ế' | 'Ề' | 'Ể' | 'Ễ' | 'Ệ' => 'e',
            'í' | 'ì' | 'ỉ' | 'ĩ' | 'ị' | 'Í' | 'Ì' | 'Ỉ' | 'Ĩ' | 'Ị' => 'i',
            'ó' | 'ò' | 'ỏ' | 'õ' | 'ọ' | 'ô' | 'ố' | 'ồ' | 'ổ' | 'ỗ' | 'ộ' | 'ơ' | 'ớ' | 'ờ'
            | 'ở' | 'ỡ' | 'ợ' | 'Ó' | 'Ò' | 'Ỏ' | 'Õ' | 'Ọ' | 'Ô' | 'Ố' | 'Ồ' | 'Ổ' | 'Ỗ' | 'Ộ'
            | 'Ơ' | 'Ớ' | 'Ờ' | 'Ở' | 'Ỡ' | 'Ợ' => 'o',
            'ú' | 'ù' | 'ủ' | 'ũ' | 'ụ' | 'ư' | 'ứ' | 'ừ' | 'ử' | 'ữ' | 'ự' | 'Ú' | 'Ù' | 'Ủ'
            | 'Ũ' | 'Ụ' | 'Ư' | 'Ứ' | 'Ừ' | 'Ử' | 'Ữ' | 'Ự' => 'u',
            'ý' | 'ỳ' | 'ỷ' | 'ỹ' | 'ỵ' | 'Ý' | 'Ỳ' | 'Ỷ' | 'Ỹ' | 'Ỵ' => 'y',
            '’' | '‘' | '`' => '\'',
            other => other.to_ascii_lowercase(),
        };
        out.push(mapped);
    }
    out
}

fn collapse_spaces(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Whole-word / whole-phrase match on a space-normalized folded clause.
#[inline]
fn hp(folded: &str, phrase: &str) -> bool {
    let padded = format!(" {} ", folded);
    padded.contains(&format!(" {} ", phrase))
}

/// Fold + normalize a clause: lowercase ASCII, punctuation (except `.` and `'`) mapped to spaces.
fn normalize_clause_folded(raw: &str) -> String {
    let folded = fold_vietnamese_ascii(raw);
    let mapped: String = folded
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '.' || c == '\'' || c.is_whitespace() {
                c
            } else {
                ' '
            }
        })
        .collect();
    collapse_spaces(&mapped)
}

/// Strip recognized Vietnamese wake words (`AirTeach ơi`, `Trợ lý ơi` and unaccented/spaced variants).
/// Returns `(had_wake_word, cleaned_original_text)`.
pub fn strip_wake_word_core(raw: &str) -> (bool, String) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return (false, String::new());
    }

    // Build mapping from folded char index to original byte offset so we preserve original casing/accents!
    let orig_chars: Vec<(usize, char)> = trimmed.char_indices().collect();
    let folded_chars: Vec<char> = orig_chars
        .iter()
        .map(|&(_, c)| {
            let s = fold_vietnamese_ascii(&c.to_string());
            s.chars().next().unwrap_or(c)
        })
        .collect();
    let folded: String = folded_chars.iter().collect();

    const WAKE_PREFIXES: [&str; 8] = [
        "airteach oi",
        "air teach oi",
        "airtech oi",
        "tro ly oi",
        "hey airteach",
        "ok airteach",
        "chao airteach",
        "airteach",
    ];

    for prefix in WAKE_PREFIXES {
        if let Some(byte_pos) = folded.find(prefix) {
            // Only strip if wake word appears near the beginning (first 24 folded bytes)
            if byte_pos <= 24 {
                let end_folded_byte = byte_pos + prefix.len();
                // Check word boundary after prefix safely via .get()
                let next_ok = folded
                    .get(end_folded_byte..)
                    .and_then(|s| s.chars().next())
                    .map(|c| !c.is_ascii_alphanumeric())
                    .unwrap_or(true);
                if next_ok {
                    // Translate folded char count to original byte index
                    let chars_before_end = folded
                        .get(..end_folded_byte)
                        .map(|s| s.chars().count())
                        .unwrap_or(orig_chars.len());
                    let orig_cut = orig_chars
                        .get(chars_before_end)
                        .map(|&(b, _)| b)
                        .unwrap_or(trimmed.len());
                    let rest = trimmed
                        .get(orig_cut..)
                        .unwrap_or("")
                        .trim_start_matches(|c: char| {
                            c.is_whitespace() || matches!(c, ',' | '.' | ':' | ';' | '!' | '-' | '—')
                        })
                        .trim();
                    return (true, collapse_spaces(rest));
                }
            }
        }
    }

    (false, collapse_spaces(trimmed))
}

fn is_explanatory_lecture(folded: &str, word_count: usize) -> bool {
    const LECTURE_MARKERS: [&str; 31] = [
        "cac em",
        "hoc sinh",
        "cac ban xem",
        "nhu vay ta thay",
        "nhu vay",
        "chung ta thay",
        "ta thay rang",
        "ta co the thay",
        "ta xoay goc nhin lai",
        "xem mat phang nay",
        "theo dinh ly",
        "theo tinh chat",
        "tu do suy ra",
        "suy ra rang",
        "ta suy ra",
        "chung minh rang",
        "chung minh",
        "gia su rang",
        "quan sat hinh",
        "xet tam giac",
        "xet mat phang",
        "bai tap nay",
        "vi du nay",
        "de bai cho",
        "ket luan rang",
        "chu y nhe",
        "nho ky",
        "ghi vao vo",
        "chep bai",
        "dung khong",
        "phai khong",
    ];

    for marker in LECTURE_MARKERS {
        if folded.contains(marker) {
            return true;
        }
    }

    // Conversational classroom narration addressed to students ("ta ... một chút ... nhé")
    if (folded.starts_with("ta ") || folded.contains(" ta "))
        && (folded.contains("mot chut")
            || folded.contains("xem ")
            || folded.ends_with(" nhe")
            || folded.ends_with(" nha")
            || folded.ends_with(" nao"))
    {
        return true;
    }

    // Purely descriptive question without imperative verb
    if word_count > 16
        && (folded.ends_with('?') || folded.contains("tai sao") || folded.contains("vi sao"))
    {
        return true;
    }

    false
}

/// Split a multi-clause Vietnamese voice command into ordered atomic clauses without breaking
/// solid names (`S.ABCD`, `ABCD.A'B'C'D'`) or decimal ratios (`0.5`).
fn split_clauses(cleaned: &str) -> Vec<String> {
    // First protect dots inside geometry names & decimals by scanning char-by-char
    let chars: Vec<char> = cleaned.chars().collect();
    let mut normalized = String::with_capacity(cleaned.len() + 16);
    for i in 0..chars.len() {
        let c = chars[i];
        if c == ',' || c == ';' {
            normalized.push('|');
        } else if c == '.' {
            let prev_alnum = i > 0 && chars[i - 1].is_ascii_alphanumeric();
            let next_geom = i + 1 < chars.len()
                && (chars[i + 1].is_ascii_uppercase() || chars[i + 1].is_ascii_digit());
            if prev_alnum && next_geom {
                normalized.push('.');
            } else {
                normalized.push('|');
            }
        } else {
            normalized.push(c);
        }
    }

    // Now split on Vietnamese conjunctions (" và ", " rồi ", " sau đó ", " tiếp theo ", " đồng thời ")
    let mut raw_parts: Vec<String> = normalized
        .split('|')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();

    const CONJ_FOLDED: [&str; 5] = [
        " sau do ",
        " dong thoi ",
        " roi ",
        " va ",
        " xong ",
    ];

    let mut final_parts: Vec<String> = Vec::new();
    for part in raw_parts.drain(..) {
        let mut queue = vec![part];
        for conj in CONJ_FOLDED {
            let mut next_queue = Vec::new();
            for item in queue {
                let item_chars: Vec<(usize, char)> = item.char_indices().collect();
                let f: String = item_chars
                    .iter()
                    .map(|&(_, ch)| fold_vietnamese_ascii(&ch.to_string()))
                    .collect();
                let mut last_orig_byte = 0usize;
                let mut search_from = 0usize;
                while let Some(rel) = f[search_from..].find(conj) {
                    let hit = search_from + rel;
                    // Avoid splitting "trái và phải" or "M và D" (short 1-word noun pair inside "nối M và D")
                    let before_f = f[..hit].trim();
                    let after_f = f[hit + conj.len()..].trim();
                    let is_point_pair_va = conj == " va "
                        && before_f
                            .split_whitespace()
                            .last()
                            .map(|w| w.len() <= 2)
                            .unwrap_or(false)
                        && after_f
                            .split_whitespace()
                            .next()
                            .map(|w| w.len() <= 2)
                            .unwrap_or(false);
                    if !is_point_pair_va {
                        let start_cidx = f[..hit].chars().count();
                        let end_cidx = f[..hit + conj.len()].chars().count();
                        let cut_start = item_chars
                            .get(start_cidx)
                            .map(|&(b, _)| b)
                            .unwrap_or(item.len());
                        let cut_end = item_chars
                            .get(end_cidx)
                            .map(|&(b, _)| b)
                            .unwrap_or(item.len());
                        let seg = item[last_orig_byte..cut_start].trim();
                        if !seg.is_empty() {
                            next_queue.push(seg.to_string());
                        }
                        last_orig_byte = cut_end;
                    }
                    search_from = hit + conj.len();
                }
                let tail = item[last_orig_byte..].trim();
                if !tail.is_empty() {
                    next_queue.push(tail.to_string());
                }
            }
            queue = next_queue;
        }
        final_parts.extend(queue);
    }
    final_parts
}

fn extract_vietnamese_steps(folded: &str) -> usize {
    for tok in folded.split_whitespace() {
        let clean = tok.trim_matches(|c: char| !c.is_ascii_alphanumeric());
        if let Ok(n) = clean.parse::<usize>() {
            if (1..=20).contains(&n) {
                return n;
            }
        }
        match clean {
            "mot" => return 1,
            "hai" => return 2,
            "ba" => return 3,
            "bon" | "tu" => return 4,
            "nam" => return 5,
            "sau" => return 6,
            "bay" => return 7,
            "tam" => return 8,
            "chin" => return 9,
            "muoi" => return 10,
            _ => {}
        }
    }
    1
}

/// Extract vertex tokens (like `["M"]`, `["S", "B"]`, `["M", "C", "D"]`, `["A'", "B'"]`) from an original clause.
/// Skips common Vietnamese lowercase words; looks at uppercase geometry tokens or explicit 1-4 letter vertex clusters.
fn extract_geometry_tokens(orig_clause: &str) -> Vec<String> {
    let mut tokens: Vec<String> = Vec::new();
    for raw_word in orig_clause.split_whitespace() {
        let w = raw_word.trim_matches(|c: char| {
            matches!(
                c,
                '(' | ')' | '[' | ']' | ',' | '.' | ':' | ';' | '!' | '?' | '"'
            )
        });
        if w.is_empty() {
            continue;
        }
        let cleaned = w.replace('’', "'").replace('‘', "'");
        let is_all_upper_geom = cleaned.chars().all(|c| c.is_ascii_uppercase() || c == '\'')
            && cleaned.chars().any(|c| c.is_ascii_uppercase())
            && cleaned.len() <= 6;
        if is_all_upper_geom {
            tokens.push(cleaned);
        }
    }
    tokens
}

fn split_vertex_cluster(cluster: &str) -> Vec<String> {
    let chars: Vec<char> = cluster.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_ascii_alphabetic() {
            let mut s = String::new();
            s.push(chars[i].to_ascii_uppercase());
            if i + 1 < chars.len() && chars[i + 1] == '\'' {
                s.push('\'');
                i += 1;
            }
            out.push(s);
        }
        i += 1;
    }
    out
}

/// Extract a vertex pair `(p1, p2)` after a keyword (e.g. `"trung diem"`, `"noi"`, `"keo dai"`, `"duong thang"`),
/// handling both uppercase `"SB"` / `"S B"` and lowercase ASR transcripts `"sb"` / `"s b"`!
fn extract_point_pair_after(orig_clause: &str, keyword_folded: &str) -> Option<(String, String)> {
    let orig_chars: Vec<(usize, char)> = orig_clause.char_indices().collect();
    let f: String = orig_chars
        .iter()
        .map(|&(_, ch)| fold_vietnamese_ascii(&ch.to_string()))
        .collect();
    let start_pos = f.find(keyword_folded).map(|i| i + keyword_folded.len())?;
    let cidx = f[..start_pos].chars().count();
    let orig_byte = orig_chars.get(cidx).map(|&(b, _)| b).unwrap_or(orig_clause.len());
    let tail = orig_clause[orig_byte..].trim();

    let mut pts: Vec<String> = Vec::new();
    const STOP_WORDS: [&str; 12] = [
        "cua", "canh", "doan", "thang", "duong", "diem", "voi", "va", "la", "tu", "den", "ra",
    ];
    for raw_w in tail.split_whitespace() {
        let w = raw_w
            .trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '\'')
            .replace('’', "'");
        if w.is_empty() {
            continue;
        }
        let wf = fold_vietnamese_ascii(&w);
        if STOP_WORDS.contains(&wf.as_str()) {
            continue;
        }
        let letters_only = w.chars().all(|c| c.is_ascii_alphabetic() || c == '\'');
        if letters_only && w.len() <= 4 {
            let split = split_vertex_cluster(&w);
            if split.len() == 2 && pts.is_empty() {
                return Some((split[0].clone(), split[1].clone()));
            }
            if split.len() == 1 {
                pts.push(split[0].clone());
                if pts.len() == 2 {
                    return Some((pts[0].clone(), pts[1].clone()));
                }
            }
        }
    }
    None
}

fn extract_plane_name_and_pts(orig_clause: &str) -> (String, Option<(String, String, String)>) {
    let orig_chars: Vec<(usize, char)> = orig_clause.char_indices().collect();
    let f: String = orig_chars
        .iter()
        .map(|&(_, ch)| fold_vietnamese_ascii(&ch.to_string()))
        .collect();
    let start = f
        .find("mat phang")
        .map(|i| i + "mat phang".len())
        .unwrap_or(0);
    let cidx = f[..start].chars().count();
    let orig_byte = orig_chars.get(cidx).map(|&(b, _)| b).unwrap_or(0);
    let tail = orig_clause[orig_byte..].trim();

    let mut collected: Vec<String> = Vec::new();
    const SKIP: [&str; 8] = ["di", "qua", "ba", "diem", "cat", "la", "ten", "goi"];
    for raw_w in tail.split_whitespace() {
        let w = raw_w
            .trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '\'')
            .replace('’', "'");
        if w.is_empty() {
            continue;
        }
        let wf = fold_vietnamese_ascii(&w);
        if SKIP.contains(&wf.as_str()) {
            continue;
        }
        if w.chars().all(|c| c.is_ascii_alphabetic() || c == '\'') && w.len() <= 6 {
            let split = split_vertex_cluster(&w);
            if split.len() == 3 {
                let name = format!("{}{}{}", split[0], split[1], split[2]);
                return (name, Some((split[0].clone(), split[1].clone(), split[2].clone())));
            }
            if split.len() == 1 {
                collected.push(split[0].clone());
                if collected.len() == 3 {
                    let name = format!("{}{}{}", collected[0], collected[1], collected[2]);
                    return (
                        name,
                        Some((
                            collected[0].clone(),
                            collected[1].clone(),
                            collected[2].clone(),
                        )),
                    );
                }
            }
        }
    }

    if collected.len() == 1 {
        return (collected[0].clone(), None);
    }
    ("P".to_string(), None)
}

fn parse_cross_section_color_token(folded: &str) -> Option<&'static str> {
    if folded.contains("xanh la") || folded.contains("xanh luc") || folded.contains("green") {
        Some("green")
    } else if folded.contains("xanh duong") || folded.contains("xanh") || folded.contains("blue") {
        Some("blue")
    } else if folded.contains("mau do") || folded.ends_with(" do") || folded.contains(" do ") || folded.contains("red") {
        Some("red")
    } else if folded.contains("cam") || folded.contains("orange") {
        Some("orange")
    } else if folded.contains("vang") || folded.contains("yellow") {
        Some("yellow")
    } else if folded.contains("tim") || folded.contains("purple") {
        Some("purple")
    } else {
        None
    }
}

fn parse_single_clause(orig_clause: &str) -> Option<(VoiceCommand, String)> {
    let trimmed = orig_clause.trim();
    if trimmed.is_empty() {
        return None;
    }
    let folded = normalize_clause_folded(trimmed);
    if folded.is_empty() {
        return None;
    }

    // --- 0. Clear board (checked first so "xóa bảng trắng" never switches mode) ---
    if folded.contains("xoa bang") || folded.contains("xoa het") || folded.contains("lam sach bang") {
        return Some((
            VoiceCommand {
                action: "CLEAR_BOARD".to_string(),
                params: json!({}),
            },
            "Đã xóa sạch bảng.".to_string(),
        ));
    }

    // --- 1. Mode Switching ---
    if folded.contains("hinh khong gian")
        || folded.contains("khong gian 3d")
        || folded.contains("che do 3d")
        || folded.contains("che do hinh hoc")
        || folded.contains("sang 3d")
    {
        return Some((
            VoiceCommand {
                action: "SWITCH_MODE".to_string(),
                params: json!({ "mode": "GEOMETRY_3D" }),
            },
            "Đã chuyển sang chế độ Hình học Không gian 3D.".to_string(),
        ));
    }
    if folded.contains("bang trang") {
        return Some((
            VoiceCommand {
                action: "SWITCH_MODE".to_string(),
                params: json!({ "mode": "WHITEBOARD" }),
            },
            "Đã chuyển sang chế độ Bảng trắng thông minh.".to_string(),
        ));
    }
    if folded.contains("day neon") || folded.contains("neon") {
        return Some((
            VoiceCommand {
                action: "SWITCH_MODE".to_string(),
                params: json!({ "mode": "NEON_STRINGS" }),
            },
            "Đã bật chế độ Dây Neon tương tác.".to_string(),
        ));
    }
    if folded.contains("trinh chieu") || folded.contains("tai lieu") || folded.contains("che do slide") {
        return Some((
            VoiceCommand {
                action: "SWITCH_MODE".to_string(),
                params: json!({ "mode": "DOCUMENT" }),
            },
            "Đã chuyển sang chế độ Trình chiếu Tài liệu.".to_string(),
        ));
    }
    if folded.contains("che do ve") || folded.contains("bat but ve") {
        return Some((
            VoiceCommand {
                action: "SWITCH_MODE".to_string(),
                params: json!({ "mode": "DRAW" }),
            },
            "Đã bật chế độ Vẽ bảng.".to_string(),
        ));
    }

    // --- 2. Cross-Section Coloring & Visibility ---
    if folded.contains("thiet dien") {
        if hp(&folded, "an") || hp(&folded, "tat") || hp(&folded, "xoa") || hp(&folded, "bo") {
            return Some((
                VoiceCommand {
                    action: "FILL_CROSS_SECTION".to_string(),
                    params: json!({ "visible": false }),
                },
                "Đã ẩn tô màu thiết diện.".to_string(),
            ));
        }
        let color = parse_cross_section_color_token(&folded).unwrap_or("yellow");
        let color_vi = match color {
            "blue" => "xanh dương",
            "red" => "đỏ",
            "orange" => "cam",
            "green" => "xanh lá",
            "purple" => "tím",
            _ => "vàng",
        };
        return Some((
            VoiceCommand {
                action: "FILL_CROSS_SECTION".to_string(),
                params: json!({ "visible": true, "color": color }),
            },
            format!("Đã tô màu thiết diện màu {}.", color_vi),
        ));
    }

    // --- 3. Sphere Overlay Commands ---
    if folded.contains("mat cau") {
        if hp(&folded, "xoa") || hp(&folded, "an") || hp(&folded, "bo") {
            return Some((
                VoiceCommand {
                    action: "REMOVE_SPHERE".to_string(),
                    params: json!({}),
                },
                "Đã xóa mặt cầu (S).".to_string(),
            ));
        }
        if folded.contains("nho lai") || folded.contains("thu nho") || folded.contains("be lai") {
            return Some((
                VoiceCommand {
                    action: "SCALE_SPHERE".to_string(),
                    params: json!({ "factor": 0.8 }),
                },
                "Đã thu nhỏ mặt cầu (S).".to_string(),
            ));
        }
        if folded.contains("to len") || folded.contains("phong to") || folded.contains("lon len") {
            return Some((
                VoiceCommand {
                    action: "SCALE_SPHERE".to_string(),
                    params: json!({ "factor": 1.25 }),
                },
                "Đã phóng to mặt cầu (S).".to_string(),
            ));
        }
        let dir = if hp(&folded, "trai") {
            Some("LEFT")
        } else if hp(&folded, "phai") {
            Some("RIGHT")
        } else if hp(&folded, "len") {
            Some("UP")
        } else if hp(&folded, "xuong") {
            Some("DOWN")
        } else {
            None
        };
        if let Some(d) = dir {
            let steps = extract_vietnamese_steps(&folded);
            return Some((
                VoiceCommand {
                    action: "MOVE_SPHERE".to_string(),
                    params: json!({ "dir": d, "steps": steps }),
                },
                format!("Đã di chuyển mặt cầu ({} lần).", steps),
            ));
        }
        return Some((
            VoiceCommand {
                action: "ADD_SPHERE".to_string(),
                params: json!({ "radius": 1.0 }),
            },
            "Đã thêm mặt cầu (S).".to_string(),
        ));
    }

    // --- 4. Cutting Planes (Add, 3-point, Remove, Translate, Tilt) ---
    if folded.contains("mat phang") {
        let (pname, maybe_3pts) = extract_plane_name_and_pts(trimmed);
        if hp(&folded, "xoa") || hp(&folded, "bo") || hp(&folded, "an") {
            return Some((
                VoiceCommand {
                    action: "REMOVE_PLANE".to_string(),
                    params: json!({ "name": pname }),
                },
                format!("Đã xóa mặt phẳng ({}).", pname),
            ));
        }
        if folded.contains("ha thap") || folded.contains("ha xuong") || hp(&folded, "xuong") {
            return Some((
                VoiceCommand {
                    action: "MOVE_PLANE".to_string(),
                    params: json!({ "name": pname, "dir": "DOWN", "step": 0.25 }),
                },
                format!("Đã hạ thấp mặt phẳng ({}).", pname),
            ));
        }
        if folded.contains("nang cao") || folded.contains("nang len") || hp(&folded, "len") {
            return Some((
                VoiceCommand {
                    action: "MOVE_PLANE".to_string(),
                    params: json!({ "name": pname, "dir": "UP", "step": 0.25 }),
                },
                format!("Đã nâng cao mặt phẳng ({}).", pname),
            ));
        }
        if folded.contains("sang trai") || folded.contains("qua trai") {
            return Some((
                VoiceCommand {
                    action: "MOVE_PLANE".to_string(),
                    params: json!({ "name": pname, "dir": "LEFT", "step": 0.25 }),
                },
                format!("Đã dịch mặt phẳng ({}) sang trái.", pname),
            ));
        }
        if folded.contains("sang phai") || folded.contains("qua phai") {
            return Some((
                VoiceCommand {
                    action: "MOVE_PLANE".to_string(),
                    params: json!({ "name": pname, "dir": "RIGHT", "step": 0.25 }),
                },
                format!("Đã dịch mặt phẳng ({}) sang phải.", pname),
            ));
        }
        if folded.contains("nghieng") || folded.contains("xoay mat phang") {
            let (pitch, roll) = if folded.contains("trai") {
                (0.0, 18.0)
            } else if folded.contains("phai") {
                (0.0, -18.0)
            } else {
                (15.0, 12.0)
            };
            return Some((
                VoiceCommand {
                    action: "TILT_PLANE".to_string(),
                    params: json!({ "name": pname, "pitch_deg": pitch, "roll_deg": roll }),
                },
                format!("Đã nghiêng mặt phẳng ({}).", pname),
            ));
        }
        if let Some((p1, p2, p3)) = maybe_3pts {
            let full = format!("{}{}{}", p1, p2, p3);
            return Some((
                VoiceCommand {
                    action: "DEFINE_PLANE_3PTS".to_string(),
                    params: json!({ "name": full, "p1": p1, "p2": p2, "p3": p3 }),
                },
                format!("Đã dựng mặt phẳng ({}).", full),
            ));
        }
        return Some((
            VoiceCommand {
                action: "ADD_PLANE".to_string(),
                params: json!({ "name": pname }),
            },
            format!("Đã thêm mặt phẳng ({}).", pname),
        ));
    }

    // Short plane-nudge phrases ("xuống nữa", "lên nữa", "hạ xuống nữa", "nâng lên nữa")
    if folded == "xuong nua" || folded == "ha xuong nua" || folded == "thap xuong" {
        return Some((
            VoiceCommand {
                action: "MOVE_PLANE".to_string(),
                params: json!({ "name": "P", "dir": "DOWN", "step": 0.25 }),
            },
            "Đã hạ thấp mặt phẳng (P) thêm.".to_string(),
        ));
    }
    if folded == "len nua" || folded == "nang len nua" || folded == "cao len" {
        return Some((
            VoiceCommand {
                action: "MOVE_PLANE".to_string(),
                params: json!({ "name": "P", "dir": "UP", "step": 0.25 }),
            },
            "Đã nâng cao mặt phẳng (P) thêm.".to_string(),
        ));
    }

    // --- 5. Special Points (Midpoint, Centroid) ---
    if folded.contains("trung diem") {
        let geom_toks = extract_geometry_tokens(trimmed);
        // Pattern A: "lấy M là trung điểm SB" -> name before "trung diem", pair after "trung diem"
        let pair = extract_point_pair_after(trimmed, "trung diem").or_else(|| {
            geom_toks
                .iter()
                .find(|t| split_vertex_cluster(t).len() == 2)
                .map(|t| {
                    let sp = split_vertex_cluster(t);
                    (sp[0].clone(), sp[1].clone())
                })
        });
        let name = {
            let before_kw = folded
                .find("trung diem")
                .map(|idx| {
                    let cidx = folded[..idx].chars().count();
                    let orig_chars: Vec<(usize, char)> = trimmed.char_indices().collect();
                    let ob = orig_chars.get(cidx).map(|&(b, _)| b).unwrap_or(0);
                    &trimmed[..ob]
                })
                .unwrap_or("");
            let before_toks = extract_geometry_tokens(before_kw);
            before_toks
                .into_iter()
                .find(|t| split_vertex_cluster(t).len() == 1)
                .or_else(|| {
                    geom_toks
                        .iter()
                        .find(|t| split_vertex_cluster(t).len() == 1)
                        .cloned()
                })
                .unwrap_or_else(|| "M".to_string())
        };
        if let Some((p1, p2)) = pair {
            return Some((
                VoiceCommand {
                    action: "ADD_MIDPOINT".to_string(),
                    params: json!({ "name": name, "p1": p1, "p2": p2 }),
                },
                format!("Đã lấy {} là trung điểm {}{}.", name, p1, p2),
            ));
        }
    }

    if folded.contains("trong tam") {
        let geom_toks = extract_geometry_tokens(trimmed);
        let tri = geom_toks
            .iter()
            .find(|t| split_vertex_cluster(t).len() == 3)
            .map(|t| split_vertex_cluster(t));
        let name = geom_toks
            .iter()
            .find(|t| split_vertex_cluster(t).len() == 1)
            .cloned()
            .unwrap_or_else(|| "G".to_string());
        if let Some(pts) = tri {
            if let (Some(p0), Some(p1), Some(p2)) = (pts.first(), pts.get(1), pts.get(2)) {
                return Some((
                    VoiceCommand {
                        action: "ADD_CENTROID".to_string(),
                        params: json!({ "name": name, "p1": p0, "p2": p1, "p3": p2 }),
                    },
                    format!(
                        "Đã dựng trọng tâm {} của tam giác {}{}{}.",
                        name, p0, p1, p2
                    ),
                ));
            }
        }
    }

    // --- 6. Solids (Set / Cycle) ---
    if folded.contains("doi hinh") || folded.contains("chuyen hinh") || folded.contains("hinh tiep theo") {
        return Some((
            VoiceCommand {
                action: "CYCLE_SOLID".to_string(),
                params: json!({}),
            },
            "Đã đổi sang hình không gian tiếp theo.".to_string(),
        ));
    }
    if folded.contains("hinh hop") {
        return Some((
            VoiceCommand {
                action: "SET_SOLID".to_string(),
                params: json!({ "kind": "BOX" }),
            },
            "Đã dựng hình hộp ABCD.A'B'C'D'.".to_string(),
        ));
    }
    if folded.contains("lap phuong") {
        return Some((
            VoiceCommand {
                action: "SET_SOLID".to_string(),
                params: json!({ "kind": "CUBE" }),
            },
            "Đã dựng hình lập phương ABCD.A'B'C'D'.".to_string(),
        ));
    }
    if folded.contains("hinh chop") || folded.contains("tu dien") {
        let compact = folded.replace([' ', '.', '-'], "");
        let is_sabc = compact.contains("sabc") && !compact.contains("sabcd")
            || folded.contains("tam giac")
            || folded.contains("tu dien");
        let (kind, lbl) = if is_sabc {
            ("PYRAMID_SABC", "hình chóp S.ABC")
        } else {
            ("PYRAMID_SABCD", "hình chóp S.ABCD")
        };
        return Some((
            VoiceCommand {
                action: "SET_SOLID".to_string(),
                params: json!({ "kind": kind }),
            },
            format!("Đã dựng {}.", lbl),
        ));
    }
    if folded.contains("lang tru") {
        return Some((
            VoiceCommand {
                action: "SET_SOLID".to_string(),
                params: json!({ "kind": "PRISM_ABC" }),
            },
            "Đã dựng hình lăng trụ ABC.A'B'C'.".to_string(),
        ));
    }
    if folded.contains("hinh tru") {
        return Some((
            VoiceCommand {
                action: "SET_SOLID".to_string(),
                params: json!({ "kind": "CYLINDER" }),
            },
            "Đã dựng hình trụ.".to_string(),
        ));
    }
    if folded.contains("hinh non") {
        return Some((
            VoiceCommand {
                action: "SET_SOLID".to_string(),
                params: json!({ "kind": "CONE" }),
            },
            "Đã dựng hình nón.".to_string(),
        ));
    }
    if folded.contains("hinh cau") {
        return Some((
            VoiceCommand {
                action: "SET_SOLID".to_string(),
                params: json!({ "kind": "SPHERE" }),
            },
            "Đã dựng hình cầu (S).".to_string(),
        ));
    }
    if folded == "ve hinh"
        || folded == "dung hinh"
        || folded == "ve hinh 3d"
        || folded == "dung hinh 3d"
        || folded == "mo hinh 3d"
    {
        return Some((
            VoiceCommand {
                action: "SWITCH_MODE".to_string(),
                params: json!({ "mode": "GEOMETRY_3D" }),
            },
            "Đã mở không gian vẽ hình học 3D.".to_string(),
        ));
    }

    // --- 7. Remove Element (line / point / segment) ---
    if (folded.starts_with("xoa ") || folded.contains(" xoa "))
        && (folded.contains("duong thang")
            || folded.contains("doan")
            || folded.contains("diem")
            || folded.contains("canh"))
    {
        if let Some((a, b)) = extract_point_pair_after(trimmed, "duong thang")
            .or_else(|| extract_point_pair_after(trimmed, "doan"))
            .or_else(|| extract_point_pair_after(trimmed, "canh"))
        {
            let target = format!("{}{}", a, b);
            return Some((
                VoiceCommand {
                    action: "REMOVE_ELEMENT".to_string(),
                    params: json!({ "target": target }),
                },
                format!("Đã xóa đường thẳng {}.", target),
            ));
        }
        if let Some(tok) = extract_geometry_tokens(trimmed).last().cloned() {
            return Some((
                VoiceCommand {
                    action: "REMOVE_ELEMENT".to_string(),
                    params: json!({ "target": tok }),
                },
                format!("Đã xóa đối tượng {}.", tok),
            ));
        }
    }

    // --- 8. Extend Edge / Infinite Line / Connect Segment ---
    if folded.contains("keo dai") {
        if let Some((p1, p2)) = extract_point_pair_after(trimmed, "keo dai") {
            return Some((
                VoiceCommand {
                    action: "EXTEND_EDGE".to_string(),
                    params: json!({ "p1": p1, "p2": p2, "factor": 1.6 }),
                },
                format!("Đã kéo dài cạnh {}{}.", p1, p2),
            ));
        }
    }

    if folded.contains("duong thang")
        && (folded.contains("noi") || folded.contains("ve") || folded.contains("dung") || folded.contains("ke"))
    {
        if let Some((p1, p2)) = extract_point_pair_after(trimmed, "duong thang") {
            return Some((
                VoiceCommand {
                    action: "ADD_INFINITE_LINE".to_string(),
                    params: json!({ "p1": p1, "p2": p2 }),
                },
                format!("Đã dựng đường thẳng {}{}.", p1, p2),
            ));
        }
    }

    if folded.starts_with("noi ") || folded.contains(" noi ") || folded.contains("doan thang") {
        if let Some((p1, p2)) = extract_point_pair_after(trimmed, "doan thang")
            .or_else(|| extract_point_pair_after(trimmed, "noi"))
        {
            return Some((
                VoiceCommand {
                    action: "CONNECT_SEGMENT".to_string(),
                    params: json!({ "p1": p1, "p2": p2 }),
                },
                format!("Đã nối đoạn thẳng {}{}.", p1, p2),
            ));
        }
    }

    // --- 9. Camera View & Slide / Board Controls ---
    if folded == "dung"
        || folded == "dung lai"
        || folded == "dung xoay"
        || folded.starts_with("dung xoay")
        || folded == "stop"
    {
        return Some((
            VoiceCommand {
                action: "STOP_VIEW".to_string(),
                params: json!({}),
            },
            "Đã dừng xoay hình.".to_string(),
        ));
    }

    if folded.starts_with("xoay") || folded.contains(" xoay ") {
        let (dir, dyaw, dpitch, dir_vi) = if folded.contains("trai") {
            ("LEFT", -22.0, 0.0, "sang trái")
        } else if folded.contains("phai") {
            ("RIGHT", 22.0, 0.0, "sang phải")
        } else if folded.contains("len") {
            ("UP", 0.0, 15.0, "lên trên")
        } else if folded.contains("xuong") {
            ("DOWN", 0.0, -15.0, "xuống dưới")
        } else {
            ("RIGHT", 22.0, 0.0, "góc nhìn")
        };
        return Some((
            VoiceCommand {
                action: "ROTATE_VIEW".to_string(),
                params: json!({
                    "dir": dir,
                    "angle_deg": 25.0,
                    "dyaw_deg": dyaw,
                    "dpitch_deg": dpitch,
                    "continuous": true
                }),
            },
            format!("Đang xoay hình {}.", dir_vi),
        ));
    }

    if folded.contains("phong to") || folded == "zoom in" {
        return Some((
            VoiceCommand {
                action: "ZOOM_VIEW".to_string(),
                params: json!({ "dir": "IN", "factor": 1.25 }),
            },
            "Đã phóng to góc nhìn.".to_string(),
        ));
    }
    if folded.contains("thu nho") || folded == "zoom out" {
        return Some((
            VoiceCommand {
                action: "ZOOM_VIEW".to_string(),
                params: json!({ "dir": "OUT", "factor": 0.8 }),
            },
            "Đã thu nhỏ góc nhìn.".to_string(),
        ));
    }

    if folded.contains("trang tiep") || folded.contains("slide tiep") || folded.contains("trang sau") {
        return Some((
            VoiceCommand {
                action: "NEXT_SLIDE".to_string(),
                params: json!({}),
            },
            "Đã chuyển sang trang tiếp theo.".to_string(),
        ));
    }
    if folded.contains("trang truoc") || folded.contains("slide truoc") {
        return Some((
            VoiceCommand {
                action: "PREV_SLIDE".to_string(),
                params: json!({}),
            },
            "Đã quay lại trang trước.".to_string(),
        ));
    }
    if folded.contains("hoan tac") || folded == "undo" || folded.contains("quay lai net") {
        return Some((
            VoiceCommand {
                action: "UNDO".to_string(),
                params: json!({}),
            },
            "Đã hoàn tác thao tác vừa rồi.".to_string(),
        ));
    }

    None
}

pub fn route_vietnamese_voice_core(
    text: &str,
    wake_triggered: bool,
    asr_confidence: f64,
) -> String {
    let t0 = Instant::now();

    let make_drop = |reason: &str, cleaned: String| -> String {
        let out = VoiceRouteOutput {
            decision: "SILENT_DROP".to_string(),
            reason: reason.to_string(),
            latency_us: t0.elapsed().as_micros() as u64,
            cleaned_text: cleaned,
            commands: Vec::new(),
            fallback_commands: Vec::new(),
            feedback_vi: String::new(),
        };
        serde_json::to_string(&out).unwrap_or_else(|_| "{}".to_string())
    };

    if !wake_triggered {
        return make_drop("wake_word_not_triggered", String::new());
    }
    if !asr_confidence.is_finite() || asr_confidence < 0.42 {
        return make_drop("low_asr_confidence", String::new());
    }

    let (_had_wake, cleaned) = strip_wake_word_core(text);
    if cleaned.is_empty() {
        return make_drop("empty_after_wake_strip", cleaned);
    }

    let folded_full = collapse_spaces(&fold_vietnamese_ascii(&cleaned));
    let word_count = folded_full.split_whitespace().count();

    // Strict Lecture Gate: explanatory classroom speech NEVER fires commands or error popups!
    if is_explanatory_lecture(&folded_full, word_count) {
        return make_drop("lecture_speech_filtered", cleaned);
    }

    let clauses = split_clauses(&cleaned);
    let mut parsed_cmds: Vec<VoiceCommand> = Vec::new();
    let mut feedbacks: Vec<String> = Vec::new();

    for clause in &clauses {
        if let Some((cmd, fb)) = parse_single_clause(clause) {
            parsed_cmds.push(cmd);
            feedbacks.push(fb);
        }
    }

    // Long prose (> 28 words) without multi-command structure -> drop silently
    if word_count > 28 && parsed_cmds.len() < 2 {
        return make_drop("long_prose_filtered", cleaned);
    }

    if parsed_cmds.is_empty() {
        return make_drop("no_actionable_command", cleaned);
    }

    let (decision, reason, feedback_vi) = if parsed_cmds.len() == 1 && clauses.len() <= 1 {
        (
            "INSTANT_EXEC".to_string(),
            "single_deterministic_command".to_string(),
            feedbacks.into_iter().next().unwrap_or_default(),
        )
    } else if parsed_cmds.len() >= 2 {
        let joined = feedbacks.join(" ");
        (
            "LLM_DECOMPOSE".to_string(),
            "multi_step_command_decomposed".to_string(),
            joined,
        )
    } else {
        // Single parsed command inside a multi-clause sentence
        (
            "INSTANT_EXEC".to_string(),
            "single_command_extracted".to_string(),
            feedbacks.into_iter().next().unwrap_or_default(),
        )
    };

    let out = VoiceRouteOutput {
        decision,
        reason,
        latency_us: t0.elapsed().as_micros() as u64,
        cleaned_text: cleaned,
        fallback_commands: parsed_cmds.clone(),
        commands: parsed_cmds,
        feedback_vi,
    };
    serde_json::to_string(&out).unwrap_or_else(|_| "{}".to_string())
}

#[pyfunction]
#[pyo3(signature = (text, wake_triggered = false, asr_confidence = 1.0))]
pub fn route_vietnamese_voice_rs(
    text: &str,
    wake_triggered: bool,
    asr_confidence: f64,
) -> PyResult<String> {
    catch_ffi_panic("route_vietnamese_voice_rs", || {
        Ok(route_vietnamese_voice_core(text, wake_triggered, asr_confidence))
    })
}

#[pyclass]
pub struct RustVoiceCommandRouter;

#[pymethods]
impl RustVoiceCommandRouter {
    #[new]
    fn new() -> Self {
        Self
    }

    #[pyo3(signature = (text, wake_triggered = false, asr_confidence = 1.0))]
    fn route(&self, text: &str, wake_triggered: bool, asr_confidence: f64) -> PyResult<String> {
        catch_ffi_panic("RustVoiceCommandRouter::route", || {
            Ok(route_vietnamese_voice_core(text, wake_triggered, asr_confidence))
        })
    }

    fn strip_wake_word(&self, text: &str) -> PyResult<(bool, String)> {
        catch_ffi_panic("RustVoiceCommandRouter::strip_wake_word", || {
            Ok(strip_wake_word_core(text))
        })
    }
}
