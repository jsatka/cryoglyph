//! Glyphon provides a simple way to render 2D text with [wgpu], [cosmic-text] and [etagere].
//!
//! [wpgu]: https://github.com/gfx-rs/wgpu
//! [cosmic-text]: https://github.com/pop-os/cosmic-text
//! [etagere]: https://github.com/nical/etagere

mod cache;
mod effect;
mod effect_atlas;
mod effect_cache;
mod effect_render;
mod error;
mod text_atlas;
mod text_render;
mod viewport;

pub use cache::Cache;
pub use effect::{
    DEFAULT_EFFECT_FRAME_GLYPHS, DEFAULT_EFFECT_FRAME_TEXELS, DEFAULT_EFFECT_FRAME_WORK,
    DEFAULT_MTSDF_MIN_PHYSICAL_FONT_SIZE, EFFECT_MTSDF_RANGE_TIERS, EFFECT_MTSDF_TEXELS_PER_EM,
    EffectBackend, EffectFallbackReason, EffectGroup, EffectOutline, EffectPrepareError,
    EffectPrepareOutcome, EffectRangeTier, EffectShadow, EffectStyle, MAX_EFFECT_GLYPH_SDF_PIXELS,
    MAX_EFFECT_GLYPH_SDF_SIDE, MAX_EFFECT_GLYPH_SEGMENTS, MAX_EFFECT_GLYPH_WORK, MAX_EFFECT_GLYPHS,
    MAX_EFFECT_NEGATIVE_GLYPHS, MAX_EFFECT_PREWARM_GLYPHS, MAX_EFFECT_SPREAD,
    MAX_EFFECT_UNION_PIXELS,
};
pub use effect_atlas::{EffectAtlas, EffectAtlasStats, EffectResidencyLease};
pub use effect_cache::{
    EffectCacheBudget, EffectCacheProgress, EffectCacheSet, EffectWorkBudget, EffectWorkUsage,
};
pub use effect_render::{EffectRenderer, EffectRendererStats};
pub use error::{PrepareError, RenderError};
pub use text_atlas::{ColorMode, TextAtlas};
pub use text_render::TextRenderer;
pub use viewport::Viewport;

use text_render::ContentType;

// Re-export all top-level types from `cosmic-text` for convenience.
#[doc(no_inline)]
pub use cosmic_text::{
    self, Action, Affinity, Attrs, AttrsList, AttrsOwned, Buffer, BufferLine, CacheKey, Color,
    Command, Cursor, Edit, Editor, Family, FamilyOwned, Font, FontSystem, LayoutCursor,
    LayoutGlyph, LayoutLine, LayoutRun, LayoutRunIter, Metrics, ShapeGlyph, ShapeLine, ShapeSpan,
    ShapeWord, Shaping, Stretch, Style, SubpixelBin, SwashCache, SwashContent, SwashImage, Weight,
    Wrap, fontdb,
};

use etagere::AllocId;

pub(crate) enum GpuCacheStatus {
    InAtlas {
        x: u16,
        y: u16,
        content_type: ContentType,
    },
    SkipRasterization,
}

pub(crate) struct GlyphDetails {
    width: u16,
    height: u16,
    gpu_cache: GpuCacheStatus,
    atlas_id: Option<AllocId>,
    top: i16,
    left: i16,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct GlyphToRender {
    pos: [i32; 2],
    dim: [u16; 2],
    uv: [u16; 2],
    color: u32,
    content_type_with_srgb: [u16; 2],
    depth: f32,
}

/// The screen resolution to use when rendering text.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Resolution {
    /// The width of the screen in pixels.
    pub width: u32,
    /// The height of the screen in pixels.
    pub height: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Params {
    screen_resolution: Resolution,
    _pad: [u32; 2],
}

/// Controls the visible area of the text. Any text outside of the visible area will be clipped.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TextBounds {
    /// The position of the left edge of the visible area.
    pub left: i32,
    /// The position of the top edge of the visible area.
    pub top: i32,
    /// The position of the right edge of the visible area.
    pub right: i32,
    /// The position of the bottom edge of the visible area.
    pub bottom: i32,
}

/// The default visible area doesn't clip any text.
impl Default for TextBounds {
    fn default() -> Self {
        Self {
            left: i32::MIN,
            top: i32::MIN,
            right: i32::MAX,
            bottom: i32::MAX,
        }
    }
}

/// A text area containing text to be rendered along with its overflow behavior.
pub struct TextArea<'a> {
    /// The buffer containing the text to be rendered.
    pub text: LayoutRunIter<'a>,
    /// The left edge of the buffer.
    pub left: f32,
    /// The top edge of the buffer.
    pub top: f32,
    /// The scaling to apply to the buffer.
    pub scale: f32,
    /// The visible bounds of the text area. This is used to clip the text and doesn't have to
    /// match the `left` and `top` values.
    pub bounds: TextBounds,
    // The default color of the text area.
    pub default_color: Color,
}
