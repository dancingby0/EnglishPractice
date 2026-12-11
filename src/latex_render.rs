//! Pure-Rust TeX-faithful LaTeX math rasterizer backed by `latex-rust` (STIX Two Math)
//! and `tiny-skia`, decoding straight into RGBA pixels for `egui::ColorImage` textures.

use std::io::Cursor;
use std::sync::OnceLock;

use anyhow::{anyhow, bail, Context, Result};
use eframe::egui::ColorImage;
use latex_rust::{latex_to_png, Color, Dim, MathFont, PngBackground, PngOptions};

#[derive(Debug, Clone)]
pub struct RenderedLatexFormula {
    pub width: usize,
    pub height: usize,
    /// Logical point size on screen (accounting for 2x HiDPI rasterization at 144 DPI).
    pub logical_width: f32,
    pub logical_height: f32,
    pub rgba: Vec<u8>,
}

impl RenderedLatexFormula {
    pub fn to_color_image(&self) -> ColorImage {
        ColorImage::from_rgba_unmultiplied([self.width, self.height], &self.rgba)
    }
}

fn shared_math_font() -> Result<&'static MathFont> {
    static FONT: OnceLock<std::result::Result<MathFont, String>> = OnceLock::new();
    match FONT.get_or_init(|| MathFont::stix_two_math().map_err(|e| format!("{e:?}"))) {
        Ok(f) => Ok(f),
        Err(msg) => bail!("加载内置 STIX Two Math 数学字体失败：{msg}"),
    }
}

/// Normalizes occasional LLM LaTeX aliases that `latex-rust` prefers in standard TeX form.
pub fn normalize_latex_for_renderer(raw: &str) -> String {
    let mut s = raw.trim().to_string();
    for (from, to) in [
        (r"\implies", r"\Rightarrow"),
        (r"\iff", r"\Leftrightarrow"),
        (r"\lvert", "|"),
        (r"\rvert", "|"),
        (r"\dots", r"\cdots"),
    ] {
        s = s.replace(from, to);
    }
    s
}

/// Renders `latex` in TeX display or inline style to unmultiplied RGBA pixels.
pub fn render_latex_formula(
    latex: &str,
    font_size_pt: i64,
    rgb: [u8; 3],
    display_style: bool,
) -> Result<RenderedLatexFormula> {
    let normalized = normalize_latex_for_renderer(latex);
    if normalized.is_empty() {
        bail!("LaTeX 公式为空");
    }
    let font = shared_math_font()?;
    let mut opt = PngOptions::new();
    opt.font_size_pt = Dim::from_i64(font_size_pt.clamp(10, 72));
    opt.dpi = Dim::from_i64(144);
    opt.color = Color::rgb(rgb[0], rgb[1], rgb[2]);
    opt.background = PngBackground::Transparent;
    opt.display = display_style;

    let png_bytes = latex_to_png(&normalized, font, &opt)
        .map_err(|err| anyhow!("渲染 LaTeX 公式失败（`{normalized}`）：{err:?}"))?;

    let mut decoder = png::Decoder::new(Cursor::new(&png_bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().context("读取公式 PNG 头信息失败")?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader
        .next_frame(&mut buf)
        .context("解码公式 PNG 像素失败")?;
    let frame = &buf[..info.buffer_size()];

    let rgba = match info.color_type {
        png::ColorType::Rgba => frame.to_vec(),
        png::ColorType::Rgb => {
            let mut out = Vec::with_capacity((info.width as usize) * (info.height as usize) * 4);
            for chunk in frame.chunks_exact(3) {
                out.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            let mut out = Vec::with_capacity((info.width as usize) * (info.height as usize) * 4);
            for chunk in frame.chunks_exact(2) {
                out.extend_from_slice(&[chunk[0], chunk[0], chunk[0], chunk[1]]);
            }
            out
        }
        png::ColorType::Grayscale => {
            let mut out = Vec::with_capacity((info.width as usize) * (info.height as usize) * 4);
            for &g in frame {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        other => bail!("不支持的公式 PNG 色彩格式：{other:?}"),
    };

    let width = info.width as usize;
    let height = info.height as usize;
    Ok(RenderedLatexFormula {
        width,
        height,
        logical_width: (width as f32) / 2.0,
        logical_height: (height as f32) / 2.0,
        rgba,
    })
}
