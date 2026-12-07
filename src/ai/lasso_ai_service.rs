//! Smart Lasso-to-AI Service (`src/ai/lasso_ai_service.rs`):
//! - Polygon ray-casting containment & tight bounding box computation with `18px` padding.
//! - Generates targeted prompts for the 4 Floating Action Bar buttons:
//!   `[Giải bằng AI]`, `[Viết lời giải lên bảng]`, `[Làm đẹp chữ/LaTeX]`, `[Giải thích nhanh]`.

use crate::core::stroke_engine::Point2D;
use serde::{Deserialize, Serialize};

pub const DEFAULT_LASSO_PADDING_PX: f32 = 18.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LassoQuickAction {
    SolveAi,
    WriteSolutionToBoard,
    BeautifyLatex,
    ExplainQuick,
}

impl LassoQuickAction {
    pub const fn prompt(self) -> &'static str {
        match self {
            Self::SolveAi => {
                "Đọc chính xác đề bài/công thức viết tay trong ảnh vùng khoanh này và giải chi tiết từng bước bằng tiếng Việt. Không dùng $$$ hay thẻ <arrow>, dùng ký hiệu toán chuẩn."
            }
            Self::WriteSolutionToBoard => {
                "Đọc bài toán trong ảnh vùng khoanh, giải ngắn gọn từng bước và đính kèm khối JSON ```whiteboard_actions\n[{\"tool\":\"solve_on_board\",\"args\":{\"steps\":[\"Bước 1: ...\",\"Bước 2: ...\"]}}]\n``` để đưa thẳng lên bảng."
            }
            Self::BeautifyLatex => {
                "Hãy nhận diện chính xác duy nhất biểu thức toán học hoặc dòng chữ trong ảnh vùng khoanh này. Chỉ trả về đúng biểu thức công thức chuẩn (ví dụ 2x + 1 = 3 hoặc \\frac{-b \\pm \\sqrt{\\Delta}}{2a}), không giải thích thừa."
            }
            Self::ExplainQuick => {
                "Tóm tắt và giải thích ngắn gọn khái niệm/công thức trong vùng khoanh này thật dễ hiểu."
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct LassoSelectionRegion {
    pub polygon: Vec<Point2D>,
    pub min_pt: Point2D,
    pub max_pt: Point2D,
}

impl LassoSelectionRegion {
    pub fn from_points(points: &[Point2D], padding: f32) -> Option<Self> {
        if points.len() < 2 {
            return None;
        }
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for p in points {
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
        }
        let min_pt = Point2D::new((min_x - padding).max(0.0), (min_y - padding).max(0.0));
        let max_pt = Point2D::new(max_x + padding, max_y + padding);
        if (max_pt.x - min_pt.x) < 16.0 || (max_pt.y - min_pt.y) < 16.0 {
            return None;
        }
        Some(Self {
            polygon: points.to_vec(),
            min_pt,
            max_pt,
        })
    }

    pub fn point_inside(&self, pt: Point2D) -> bool {
        if self.polygon.len() < 5 {
            return pt.x >= self.min_pt.x
                && pt.x <= self.max_pt.x
                && pt.y >= self.min_pt.y
                && pt.y <= self.max_pt.y;
        }
        let mut inside = false;
        let n = self.polygon.len();
        let mut j = n - 1;
        for i in 0..n {
            let pi = self.polygon[i];
            let pj = self.polygon[j];
            let dy = pj.y - pi.y;
            let intersect = ((pi.y > pt.y) != (pj.y > pt.y))
                && dy.abs() > 1e-9
                && (pt.x < (pj.x - pi.x) * (pt.y - pi.y) / dy + pi.x);
            if intersect {
                inside = !inside;
            }
            j = i;
        }
        inside
    }

    pub fn contains_stroke(&self, pts: &[Point2D]) -> bool {
        if pts.is_empty() {
            return false;
        }
        let hits = pts.iter().filter(|&&p| self.point_inside(p)).count();
        hits * 5 >= pts.len() * 2
    }
}

fn strip_md_line_wrappers(mut s: &str) -> &str {
    s = s.trim();
    loop {
        let before = s;
        // Strip leading markdown headings / blockquotes / list bullets
        if let Some(rest) = s.strip_prefix('#') {
            s = rest.trim_start_matches('#').trim_start();
        } else if let Some(rest) = s.strip_prefix('>') {
            s = rest.trim_start();
        } else if let Some(rest) = s.strip_prefix("- ") {
            s = rest.trim_start();
        } else if let Some(rest) = s.strip_prefix("* ") {
            s = rest.trim_start();
        } else if let Some(rest) = s.strip_prefix("**") {
            s = rest.trim_start();
        } else if let Some(rest) = s.strip_prefix("__") {
            s = rest.trim_start();
        } else if s.starts_with('*') && !s.starts_with("**") {
            s = s[1..].trim_start();
        }
        if let Some(rest) = s.strip_suffix("**") {
            s = rest.trim_end();
        } else if let Some(rest) = s.strip_suffix("__") {
            s = rest.trim_end();
        } else if s.ends_with('*') && !s.ends_with("**") {
            s = s[..s.len() - 1].trim_end();
        }
        if s == before {
            break;
        }
    }
    s.trim()
}

fn has_math_token(s: &str) -> bool {
    s.chars().any(|c| {
        c.is_ascii_digit()
            || matches!(
                c,
                '\\' | '=' | '+' | '-' | '*' | '/' | '^' | '_' | '{' | '}' | '(' | ')' | '[' | ']'
            )
    })
}

fn strip_prefix_ci<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let mut s_chars = s.char_indices();
    for p_ch in prefix.chars() {
        let (_, s_ch) = s_chars.next()?;
        if !s_ch
            .to_lowercase()
            .zip(p_ch.to_lowercase())
            .all(|(a, b)| a == b)
        {
            return None;
        }
        if s_ch.to_lowercase().count() != p_ch.to_lowercase().count() {
            return None;
        }
    }
    match s_chars.next() {
        Some((byte_idx, _)) => Some(s[byte_idx..].trim()),
        None => Some(""),
    }
}

fn strip_preamble_prefix(raw_line: &str) -> Option<&str> {
    let line = strip_md_line_wrappers(raw_line);
    if line.is_empty() {
        return Some("");
    }
    if let Some(colon_idx) = line.find(':') {
        let head = line[..colon_idx].trim();
        let after = line[colon_idx + 1..].trim();
        let head_low = head.to_lowercase();
        let known_single = matches!(
            head_low.as_str(),
            "latex"
                | "tex"
                | "math"
                | "output"
                | "result"
                | "answer"
                | "formula"
                | "equation"
                | "expression"
                | "solution"
                | "kết quả"
                | "đáp án"
                | "lời giải"
                | "công thức"
                | "biểu thức"
                | "here is"
                | "here's"
                | "sure"
                | "certainly"
                | "of course"
                | "dưới đây là"
        );
        let word_count = head.split_whitespace().count();
        let has_digit = head.chars().any(|c| c.is_ascii_digit());
        let has_math_op = head.chars().any(|c| {
            matches!(
                c,
                '\\' | '='
                    | '+'
                    | '-'
                    | '*'
                    | '/'
                    | '^'
                    | '_'
                    | '$'
                    | '{'
                    | '}'
                    | '('
                    | ')'
                    | '['
                    | ']'
                    | '<'
                    | '>'
            )
        });
        if known_single || (head.len() <= 72 && word_count >= 2 && !has_digit && !has_math_op) {
            return Some(after);
        }
    }

    let standalone_prefixes = [
        "certainly!",
        "certainly,",
        "of course!",
        "of course,",
        "sure!",
        "sure,",
        "here is",
        "here are",
        "here's",
        "below is",
    ];
    for p in standalone_prefixes {
        if let Some(rest) = strip_prefix_ci(line, p) {
            return Some(rest.trim());
        }
    }
    None
}

fn is_postamble_line(raw_line: &str) -> bool {
    let line = strip_md_line_wrappers(raw_line);
    let prefixes = [
        "hope this helps",
        "let me know",
        "if you need",
        "note:",
        "hy vọng",
        "nếu bạn cần",
        "chú ý:",
        "lưu ý:",
        "giải thích:",
    ];
    prefixes
        .iter()
        .any(|p| strip_prefix_ci(line, p).is_some())
}

fn is_single_outer_delimiter_pair(s: &str, open: &str, close: &str) -> bool {
    if !s.starts_with(open) || !s.ends_with(close) || s.len() < open.len() + close.len() {
        return false;
    }
    let inner = &s[open.len()..s.len() - close.len()];
    if open == "$$" && close == "$$" {
        return !inner.contains("$$");
    }
    let bytes = inner.as_bytes();
    let open_b = open.as_bytes();
    let close_b = close.as_bytes();
    let mut depth = 1_i32;
    let mut i = 0_usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'\\' {
                i += 2;
                continue;
            }
            if i + open_b.len() <= bytes.len() && &bytes[i..i + open_b.len()] == open_b {
                depth += 1;
                i += open_b.len();
                continue;
            }
            if i + close_b.len() <= bytes.len() && &bytes[i..i + close_b.len()] == close_b {
                depth -= 1;
                if depth == 0 {
                    return false;
                }
                i += close_b.len();
                continue;
            }
        }
        i += 1;
    }
    depth == 1
}

fn unwrap_outer_math_delimiters(mut s: &str) -> String {
    loop {
        let before = s;
        s = s.trim();
        if is_single_outer_delimiter_pair(s, "$$", "$$") {
            s = s[2..s.len() - 2].trim();
        } else if is_single_outer_delimiter_pair(s, r"\[", r"\]") {
            s = s[2..s.len() - 2].trim();
        } else if is_single_outer_delimiter_pair(s, r"\(", r"\)") {
            s = s[2..s.len() - 2].trim();
        } else if s.starts_with('$')
            && s.ends_with('$')
            && s.len() >= 2
            && s.chars().filter(|&c| c == '$').count() == 2
        {
            s = s[1..s.len() - 1].trim();
        } else if s.starts_with('`')
            && s.ends_with('`')
            && s.len() >= 2
            && s.chars().filter(|&c| c == '`').count() == 2
        {
            s = s[1..s.len() - 1].trim();
        } else if s.starts_with("**")
            && s.ends_with("**")
            && s.len() >= 4
            && !s[2..s.len() - 2].contains("**")
        {
            s = s[2..s.len() - 2].trim();
        } else if s.starts_with("__")
            && s.ends_with("__")
            && s.len() >= 4
            && !s[2..s.len() - 2].contains("__")
        {
            s = s[2..s.len() - 2].trim();
        }
        if s == before {
            break;
        }
    }
    s.trim().to_string()
}

fn extract_single_enclosed_math(line: &str) -> Option<String> {
    for (open, close) in [("$$", "$$"), (r"\[", r"\]"), (r"\(", r"\)")] {
        if let Some(start) = line.find(open) {
            let after_open = &line[start + open.len()..];
            if let Some(end_rel) = after_open.find(close) {
                let before = line[..start].trim();
                let after = after_open[end_rel + close.len()..].trim();
                let inner = after_open[..end_rel].trim();
                let outside_has_prose = !before.is_empty() || !after.is_empty();
                if outside_has_prose
                    && !has_math_token(before)
                    && !has_math_token(after)
                    && !inner.is_empty()
                    && has_math_token(inner)
                {
                    return Some(inner.to_string());
                }
            }
        }
    }
    if line.chars().filter(|&c| c == '$').count() == 2 {
        if let Some(start) = line.find('$') {
            let after_open = &line[start + 1..];
            if let Some(end_rel) = after_open.find('$') {
                let before = line[..start].trim();
                let after = after_open[end_rel + 1..].trim();
                let inner = after_open[..end_rel].trim();
                let outside_has_prose = !before.is_empty() || !after.is_empty();
                if outside_has_prose
                    && !has_math_token(before)
                    && !has_math_token(after)
                    && !inner.is_empty()
                    && has_math_token(inner)
                {
                    return Some(inner.to_string());
                }
            }
        }
    }
    None
}

fn extract_fenced_block_body(input: &str) -> String {
    // Drop ```whiteboard_actions ... ``` blocks first if any
    let mut cleaned = input.to_string();
    while let Some(wb_start) = cleaned.find("```whiteboard_actions") {
        let after = &cleaned[wb_start + "```whiteboard_actions".len()..];
        if let Some(wb_end) = after.find("```") {
            let end_idx = wb_start + "```whiteboard_actions".len() + wb_end + 3;
            cleaned.replace_range(wb_start..end_idx, "");
        } else {
            cleaned.truncate(wb_start);
            break;
        }
    }
    let cleaned = cleaned.trim();

    if let Some(open_idx) = cleaned.find("```") {
        let after_open = &cleaned[open_idx + 3..];
        if let Some(close_rel) = after_open.find("```") {
            let mut inner = &after_open[..close_rel];
            if let Some(nl) = inner.find('\n') {
                let first = inner[..nl].trim().to_ascii_lowercase();
                if matches!(first.as_str(), "" | "latex" | "tex" | "math" | "text") {
                    inner = &inner[nl + 1..];
                }
            } else {
                for tag in ["latex", "tex", "math", "text"] {
                    if inner
                        .get(..tag.len())
                        .map(|h| h.eq_ignore_ascii_case(tag))
                        .unwrap_or(false)
                    {
                        inner = &inner[tag.len()..];
                        break;
                    }
                }
            }
            return inner.trim().to_string();
        }
    }

    let mut s = cleaned.to_string();
    for fence in ["```latex", "```tex", "```math", "```text", "```"] {
        if let Some(rest) = strip_prefix_ci(&s, fence) {
            s = rest.to_string();
            break;
        }
    }
    if s.ends_with("```") {
        s = s[..s.len() - 3].trim().to_string();
    }
    s
}

pub fn extract_clean_beautified_formula(reply: &str) -> String {
    let trimmed = reply.trim();
    if trimmed.is_empty() {
        return String::new();
    }

    let fenced_body = extract_fenced_block_body(trimmed);
    let mut lines: Vec<String> = fenced_body
        .lines()
        .map(|l| l.trim().to_string())
        .collect();

    // Strip conversational preamble lines from the top
    while !lines.is_empty() {
        let head = lines[0].clone();
        if head.is_empty() {
            lines.remove(0);
            continue;
        }
        if let Some(remainder) = strip_preamble_prefix(&head) {
            if !remainder.is_empty() && has_math_token(remainder) {
                lines[0] = remainder.to_string();
                break;
            }
            lines.remove(0);
            continue;
        }
        break;
    }

    // Strip conversational postamble lines from the bottom
    while !lines.is_empty() {
        let tail = &lines[lines.len() - 1];
        if tail.is_empty() || is_postamble_line(tail) {
            lines.pop();
            continue;
        }
        break;
    }

    let body = lines
        .into_iter()
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .to_string();
    if body.is_empty() {
        return String::new();
    }

    let unwrapped = unwrap_outer_math_delimiters(&body);
    if !unwrapped.contains('\n') {
        if let Some(inline_math) = extract_single_enclosed_math(&unwrapped) {
            return unwrap_outer_math_delimiters(&inline_math);
        }
    }
    unwrapped
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lasso_polygon_bbox_and_containment() {
        let poly = vec![
            Point2D::new(100.0, 100.0),
            Point2D::new(220.0, 100.0),
            Point2D::new(220.0, 180.0),
            Point2D::new(100.0, 180.0),
            Point2D::new(100.0, 105.0),
        ];
        let reg = LassoSelectionRegion::from_points(&poly, DEFAULT_LASSO_PADDING_PX).unwrap();
        assert!((reg.min_pt.x - 82.0).abs() < 1e-3);
        assert!(reg.contains_stroke(&[Point2D::new(150.0, 140.0), Point2D::new(180.0, 140.0)]));
        assert!(!reg.contains_stroke(&[Point2D::new(400.0, 400.0), Point2D::new(420.0, 420.0)]));
    }

    #[test]
    fn test_extract_clean_beautified_formula_preserves_multiline_math() {
        let reply = "Sure, here is the formula:\n```latex\n$$\n\\begin{cases}\nx + y = 5 \\\\\nx - y = 1\n\\end{cases}\n$$\n```\nHope this helps!";
        let extracted = extract_clean_beautified_formula(reply);
        assert_eq!(
            extracted,
            "\\begin{cases}\nx + y = 5 \\\\\nx - y = 1\n\\end{cases}"
        );

        let single = "Kết quả là: $2x + 1 = 3$";
        assert_eq!(extract_clean_beautified_formula(single), "2x + 1 = 3");

        let bracketed = "\\[\n\\frac{-b \\pm \\sqrt{\\Delta}}{2a}\n\\]";
        assert_eq!(
            extract_clean_beautified_formula(bracketed),
            "\\frac{-b \\pm \\sqrt{\\Delta}}{2a}"
        );

        let md_wrapped = "### **Đây là công thức toán học:**\n**$$\\int_0^1 x^2\\,dx = \\frac{1}{3}$$**\n*Hy vọng hữu ích!*";
        assert_eq!(
            extract_clean_beautified_formula(md_wrapped),
            "\\int_0^1 x^2\\,dx = \\frac{1}{3}"
        );

        let bold_vi = "**Kết quả:**\n`2x + 1 = 3`\n- Lưu ý: kiểm tra lại nghiệm.";
        assert_eq!(extract_clean_beautified_formula(bold_vi), "2x + 1 = 3");

        let inline_prose = "Inline $x^2 + 1 = 0$ is here";
        assert_eq!(extract_clean_beautified_formula(inline_prose), "x^2 + 1 = 0");
    }

    #[test]
    fn test_extract_clean_beautified_formula_preserves_operators_balanced_delims_and_multiword_preamble() {
        // Leading math operators / inequalities must NOT be stripped by markdown list/quote rules
        assert_eq!(extract_clean_beautified_formula("- x + 1 = 0"), "- x + 1 = 0");
        assert_eq!(extract_clean_beautified_formula("> 0"), "> 0");
        assert_eq!(extract_clean_beautified_formula("$- x + 1 = 0$"), "- x + 1 = 0");
        assert_eq!(extract_clean_beautified_formula("$> 0$"), "> 0");

        // Unbalanced multi-block outer delimiters must NOT be stripped into broken delimiters
        assert_eq!(
            extract_clean_beautified_formula("$$a=1$$\nand\n$$b=2$$"),
            "$$a=1$$\nand\n$$b=2$$"
        );
        assert_eq!(
            extract_clean_beautified_formula("\\[a=1\\]\nand\n\\[b=2\\]"),
            "\\[a=1\\]\nand\n\\[b=2\\]"
        );

        // Multi-word conversational preambles must be stripped cleanly without eating math
        assert_eq!(
            extract_clean_beautified_formula("Here is the solution: x^2 + 1 = 0"),
            "x^2 + 1 = 0"
        );
        assert_eq!(
            extract_clean_beautified_formula("f: \\mathbb{R} \\to \\mathbb{R}"),
            "f: \\mathbb{R} \\to \\mathbb{R}"
        );
        assert_eq!(
            extract_clean_beautified_formula("\\[a=1\\] and \\[b=2\\]"),
            "\\[a=1\\] and \\[b=2\\]"
        );
    }

    #[test]
    fn test_lasso_point_inside_diamond_and_circle_polygons() {
        let diamond = vec![
            Point2D::new(300.0, 200.0),
            Point2D::new(400.0, 250.0),
            Point2D::new(300.0, 300.0),
            Point2D::new(200.0, 250.0),
            Point2D::new(300.0, 200.0),
        ];
        let d_reg = LassoSelectionRegion::from_points(&diamond, DEFAULT_LASSO_PADDING_PX).unwrap();
        assert!(d_reg.point_inside(Point2D::new(300.0, 250.0)));
        assert!(!d_reg.point_inside(Point2D::new(210.0, 210.0)));
        assert!(d_reg.contains_stroke(&[
            Point2D::new(270.0, 250.0),
            Point2D::new(300.0, 250.0),
            Point2D::new(330.0, 250.0),
        ]));
        assert!(!d_reg.contains_stroke(&[
            Point2D::new(205.0, 205.0),
            Point2D::new(225.0, 205.0),
        ]));

        // 16-gon circle lasso around (500, 300) with radius 80
        let circle: Vec<Point2D> = (0..=16)
            .map(|i| {
                let a = (i as f32 / 16.0) * std::f32::consts::TAU;
                Point2D::new(500.0 + 80.0 * a.cos(), 300.0 + 80.0 * a.sin())
            })
            .collect();
        let c_reg = LassoSelectionRegion::from_points(&circle, DEFAULT_LASSO_PADDING_PX).unwrap();
        assert!(c_reg.point_inside(Point2D::new(500.0, 300.0)));
        assert!(!c_reg.point_inside(Point2D::new(430.0, 230.0)));
        assert!(c_reg.contains_stroke(&[
            Point2D::new(470.0, 300.0),
            Point2D::new(530.0, 300.0),
        ]));
        assert!(!c_reg.contains_stroke(&[
            Point2D::new(425.0, 225.0),
            Point2D::new(435.0, 225.0),
        ]));
    }
}
