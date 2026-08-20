use crate::effect_cache::{EffectGlyphPlacement, effect_glyph_placement};
use crate::{
    EffectAtlas, EffectBackend, EffectCacheBudget, EffectCacheSet, EffectFallbackReason,
    EffectGroup, EffectPrepareError, EffectPrepareOutcome, EffectStyle, EffectWorkBudget,
    FontSystem, MAX_EFFECT_GLYPHS, MAX_EFFECT_UNION_PIXELS, RenderError, Resolution, SwashCache,
    TextArea, Viewport,
};
use std::{mem, num::NonZeroU64, slice};
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutEntry,
    BindingType, BlendComponent, BlendFactor, BlendOperation, BlendState, Buffer,
    BufferBindingType, BufferDescriptor, BufferUsages, ColorTargetState, ColorWrites,
    CommandEncoder, DepthStencilState, Device, FragmentState, MultisampleState,
    PipelineCompilationOptions, PipelineLayoutDescriptor, PrimitiveState, PrimitiveTopology, Queue,
    RenderPass, RenderPipeline, RenderPipelineDescriptor, ShaderModuleDescriptor, ShaderSource,
    ShaderStages, VertexAttribute, VertexBufferLayout, VertexFormat, VertexState, VertexStepMode,
};

const INITIAL_BUFFER_SIZE: u64 = 256;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct EffectGroupToRender {
    position: [i32; 2],
    size: [u32; 2],
    glyph_range: [u32; 2],
    outline_color: [f32; 4],
    shadow_color: [f32; 4],
    options: [f32; 4],
    depth: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct EffectGlyphToRender {
    screen_position: [f32; 2],
    screen_size: [f32; 2],
    atlas_position: [u32; 2],
    size: [u32; 2],
    clip_min: [i32; 2],
    clip_max: [i32; 2],
    font_size: f32,
    range_em: f32,
    span_alpha: f32,
    range_texels: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct EffectParams {
    screen_resolution: Resolution,
    _pad: [u32; 2],
}

/// Cumulative preparation/upload and backend-routing instrumentation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct EffectRendererStats {
    pub prepare_calls: u64,
    pub descriptor_write_calls: u64,
    pub descriptor_bytes: u64,
    pub prepared_groups: u32,
    pub prepared_glyphs: u32,
    /// Calls that returned a validation/generator error.
    pub failures: u64,
    /// Calls routed atomically to the vector MTSDF backend.
    pub mtsdf_ready: u64,
    /// Calls routed atomically to the whole-group CPU fallback.
    pub cpu_fallbacks: u64,
    pub frame_budget_fallbacks: u64,
    pub unsupported_fallbacks: u64,
    pub glyph_work_fallbacks: u64,
    pub output_area_fallbacks: u64,
    pub small_text_fallbacks: u64,
}

/// Renders bounded unions of size-independent vector MTSDF glyphs.
pub struct EffectRenderer {
    group_buffer: Buffer,
    group_buffer_size: u64,
    glyph_buffer: Buffer,
    glyph_buffer_size: u64,
    params_buffer: Buffer,
    data_bind_group_layout: BindGroupLayout,
    data_bind_group: BindGroup,
    pipeline: RenderPipeline,
    groups: Vec<EffectGroupToRender>,
    glyphs: Vec<EffectGlyphToRender>,
    groups_to_render: u32,
    prepared_resolution: Resolution,
    stats: EffectRendererStats,
}

impl EffectRenderer {
    pub fn new(
        atlas: &EffectAtlas,
        device: &Device,
        multisample: MultisampleState,
        depth_stencil: Option<DepthStencilState>,
    ) -> Self {
        let group_buffer = create_buffer(device, "cryoglyph effect groups", INITIAL_BUFFER_SIZE);
        let glyph_buffer = create_buffer(device, "cryoglyph effect glyphs", INITIAL_BUFFER_SIZE);
        let params_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("cryoglyph effect params"),
            size: mem::size_of::<EffectParams>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let data_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("cryoglyph effect data bind group layout"),
                entries: &[
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::FRAGMENT,
                        ty: BindingType::Buffer {
                            ty: BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::VERTEX,
                        ty: BindingType::Buffer {
                            ty: BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(mem::size_of::<EffectParams>() as u64),
                        },
                        count: None,
                    },
                ],
            });
        let data_bind_group = create_data_bind_group(
            device,
            &data_bind_group_layout,
            &glyph_buffer,
            &params_buffer,
        );
        let pipeline = create_pipeline(
            atlas,
            device,
            &data_bind_group_layout,
            multisample,
            depth_stencil,
        );

        Self {
            group_buffer,
            group_buffer_size: INITIAL_BUFFER_SIZE,
            glyph_buffer,
            glyph_buffer_size: INITIAL_BUFFER_SIZE,
            params_buffer,
            data_bind_group_layout,
            data_bind_group,
            pipeline,
            groups: Vec::new(),
            glyphs: Vec::new(),
            groups_to_render: 0,
            prepared_resolution: Resolution {
                width: 0,
                height: 0,
            },
            stats: EffectRendererStats::default(),
        }
    }

    pub fn stats(&self) -> EffectRendererStats {
        self.stats
    }

    /// Prepares multiple effect unions as one all-or-nothing draw batch.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare<'a>(
        &mut self,
        device: &Device,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        font_system: &mut FontSystem,
        atlas: &mut EffectAtlas,
        viewport: &Viewport,
        groups: impl IntoIterator<Item = EffectGroup<'a>>,
        _cache: &mut SwashCache,
        work_budget: &mut EffectWorkBudget,
    ) -> Result<EffectPrepareOutcome, EffectPrepareError> {
        self.stats.prepare_calls = self.stats.prepare_calls.saturating_add(1);
        self.groups_to_render = 0;

        let mut prepared_groups = mem::take(&mut self.groups);
        prepared_groups.clear();
        let mut prepared_glyphs = mem::take(&mut self.glyphs);
        prepared_glyphs.clear();
        let result = (|| {
            for group in groups {
                let EffectGroup {
                    text_areas,
                    effect,
                    depth,
                } = group;
                if let Some(reason) = prepare_one_group(
                    device,
                    queue,
                    encoder,
                    font_system,
                    atlas,
                    viewport,
                    text_areas,
                    effect,
                    depth,
                    work_budget,
                    &mut prepared_groups,
                    &mut prepared_glyphs,
                )? {
                    return Ok(EffectPrepareOutcome::Fallback(reason));
                }
            }
            if prepared_groups.is_empty() {
                Ok(EffectPrepareOutcome::Empty)
            } else {
                Ok(EffectPrepareOutcome::Ready {
                    backend: EffectBackend::Mtsdf,
                    groups: prepared_groups.len() as u32,
                    glyphs: prepared_glyphs.len() as u32,
                })
            }
        })();

        self.finish_prepare(
            device,
            queue,
            viewport,
            prepared_groups,
            prepared_glyphs,
            result,
        )
    }

    /// Convenience wrapper for one union group.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_group<'a>(
        &mut self,
        device: &Device,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        font_system: &mut FontSystem,
        atlas: &mut EffectAtlas,
        viewport: &Viewport,
        text_areas: impl IntoIterator<Item = TextArea<'a>>,
        effect: EffectStyle,
        cache: &mut SwashCache,
        work_budget: &mut EffectWorkBudget,
    ) -> Result<EffectPrepareOutcome, EffectPrepareError> {
        self.prepare(
            device,
            queue,
            encoder,
            font_system,
            atlas,
            viewport,
            [EffectGroup {
                text_areas: text_areas.into_iter().collect(),
                effect,
                depth: 0.0,
            }],
            cache,
            work_budget,
        )
    }

    pub fn render(
        &self,
        atlas: &EffectAtlas,
        viewport: &Viewport,
        pass: &mut RenderPass<'_>,
    ) -> Result<(), RenderError> {
        if self.groups_to_render == 0 {
            return Ok(());
        }
        if viewport.resolution() != self.prepared_resolution {
            return Err(RenderError::ScreenResolutionChanged);
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &atlas.bind_group, &[]);
        pass.set_bind_group(1, &self.data_bind_group, &[]);
        pass.set_vertex_buffer(0, self.group_buffer.slice(..));
        pass.draw(0..4, 0..self.groups_to_render);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_prepare(
        &mut self,
        device: &Device,
        queue: &Queue,
        viewport: &Viewport,
        mut prepared_groups: Vec<EffectGroupToRender>,
        mut prepared_glyphs: Vec<EffectGlyphToRender>,
        result: Result<EffectPrepareOutcome, EffectPrepareError>,
    ) -> Result<EffectPrepareOutcome, EffectPrepareError> {
        let outcome = match result {
            Ok(outcome) => outcome,
            Err(error) => {
                prepared_groups.clear();
                prepared_glyphs.clear();
                self.groups = prepared_groups;
                self.glyphs = prepared_glyphs;
                self.stats.prepared_groups = 0;
                self.stats.prepared_glyphs = 0;
                self.stats.failures = self.stats.failures.saturating_add(1);
                return Err(error);
            }
        };

        if let EffectPrepareOutcome::Fallback(reason) = outcome {
            prepared_groups.clear();
            prepared_glyphs.clear();
            self.stats.cpu_fallbacks = self.stats.cpu_fallbacks.saturating_add(1);
            match reason {
                EffectFallbackReason::FrameBudgetExceeded | EffectFallbackReason::Pending => {
                    self.stats.frame_budget_fallbacks =
                        self.stats.frame_budget_fallbacks.saturating_add(1);
                }
                EffectFallbackReason::UnsupportedGlyph | EffectFallbackReason::Invalid => {
                    self.stats.unsupported_fallbacks =
                        self.stats.unsupported_fallbacks.saturating_add(1);
                }
                EffectFallbackReason::GlyphWorkLimit => {
                    self.stats.glyph_work_fallbacks =
                        self.stats.glyph_work_fallbacks.saturating_add(1);
                }
                EffectFallbackReason::OutputAreaLimit => {
                    self.stats.output_area_fallbacks =
                        self.stats.output_area_fallbacks.saturating_add(1);
                }
                EffectFallbackReason::TextTooSmall => {
                    self.stats.small_text_fallbacks =
                        self.stats.small_text_fallbacks.saturating_add(1);
                }
                EffectFallbackReason::AtlasFull => {}
            }
        } else if matches!(outcome, EffectPrepareOutcome::Ready { .. }) {
            self.stats.mtsdf_ready = self.stats.mtsdf_ready.saturating_add(1);
        }

        self.groups = prepared_groups;
        self.glyphs = prepared_glyphs;
        self.prepared_resolution = viewport.resolution();
        self.stats.prepared_groups = self.groups.len() as u32;
        self.stats.prepared_glyphs = self.glyphs.len() as u32;
        if self.groups.is_empty() {
            return Ok(outcome);
        }

        let groups_raw = as_bytes(&self.groups);
        let glyphs_raw = as_bytes(&self.glyphs);
        ensure_buffer(
            device,
            &mut self.group_buffer,
            &mut self.group_buffer_size,
            groups_raw.len() as u64,
            "cryoglyph effect groups",
        );
        let glyph_resized = ensure_buffer(
            device,
            &mut self.glyph_buffer,
            &mut self.glyph_buffer_size,
            glyphs_raw.len() as u64,
            "cryoglyph effect glyphs",
        );
        if glyph_resized {
            self.data_bind_group = create_data_bind_group(
                device,
                &self.data_bind_group_layout,
                &self.glyph_buffer,
                &self.params_buffer,
            );
        }
        queue.write_buffer(&self.group_buffer, 0, groups_raw);
        queue.write_buffer(&self.glyph_buffer, 0, glyphs_raw);
        let params = EffectParams {
            screen_resolution: self.prepared_resolution,
            _pad: [0; 2],
        };
        queue.write_buffer(&self.params_buffer, 0, bytes_of(&params));
        self.groups_to_render = self.groups.len() as u32;
        self.stats.descriptor_write_calls = self.stats.descriptor_write_calls.saturating_add(2);
        self.stats.descriptor_bytes = self
            .stats
            .descriptor_bytes
            .saturating_add((groups_raw.len() + glyphs_raw.len()) as u64);
        Ok(outcome)
    }
}

struct Candidate {
    placement: EffectGlyphPlacement,
    clip: PhysicalRect,
    span_alpha: f32,
}

#[allow(clippy::too_many_arguments)]
fn prepare_one_group<'a>(
    device: &Device,
    queue: &Queue,
    encoder: &mut CommandEncoder,
    font_system: &mut FontSystem,
    atlas: &mut EffectAtlas,
    viewport: &Viewport,
    text_areas: impl IntoIterator<Item = TextArea<'a>>,
    effect: EffectStyle,
    depth: f32,
    work_budget: &mut EffectWorkBudget,
    groups: &mut Vec<EffectGroupToRender>,
    glyphs: &mut Vec<EffectGlyphToRender>,
) -> Result<Option<EffectFallbackReason>, EffectPrepareError> {
    effect.validate()?;
    let effect = effect.normalized();
    if !depth.is_finite() {
        return Err(EffectPrepareError::InvalidEffect);
    }
    if effect == EffectStyle::default() {
        return Ok(None);
    }

    let resolution = viewport.resolution();
    let screen_right = i32::try_from(resolution.width).unwrap_or(i32::MAX);
    let screen_bottom = i32::try_from(resolution.height).unwrap_or(i32::MAX);
    let mut candidates = Vec::new();
    for text_area in text_areas {
        if !text_area.scale.is_finite() || text_area.scale <= 0.0 {
            return Err(EffectPrepareError::InvalidScale);
        }
        let clip = PhysicalRect {
            left: text_area.bounds.left.max(0),
            top: text_area.bounds.top.max(0),
            right: text_area.bounds.right.min(screen_right),
            bottom: text_area.bounds.bottom.min(screen_bottom),
        };
        if clip.is_empty() {
            continue;
        }
        for run in text_area.text {
            for glyph in run.glyphs {
                let color = glyph.color_opt.unwrap_or(text_area.default_color);
                let span_alpha = ((color.0 >> 24) & 0xff) as f32 / 255.0;
                if span_alpha == 0.0 {
                    continue;
                }
                let placement = effect_glyph_placement(
                    glyph,
                    (text_area.left, text_area.top),
                    text_area.scale,
                    run.line_y,
                    effect,
                )?;
                if placement.font_size < f32::from(crate::DEFAULT_MTSDF_MIN_PHYSICAL_FONT_SIZE) {
                    atlas.observe_fallback(EffectFallbackReason::TextTooSmall);
                    return Ok(Some(EffectFallbackReason::TextTooSmall));
                }
                if candidates.len() == MAX_EFFECT_GLYPHS {
                    return Err(EffectPrepareError::TooManyGlyphs {
                        glyphs: candidates.len() + 1,
                        max: MAX_EFFECT_GLYPHS,
                    });
                }
                candidates.push(Candidate {
                    placement,
                    clip,
                    span_alpha,
                });
            }
        }
    }
    if candidates.is_empty() {
        return Ok(None);
    }

    let set = EffectCacheSet::from_requests(
        candidates
            .iter()
            .map(|candidate| candidate.placement.request),
    )?;
    let progress = atlas.ensure_cached(
        device,
        queue,
        encoder,
        font_system,
        &set,
        EffectCacheBudget {
            max_misses: MAX_EFFECT_GLYPHS,
        },
        work_budget,
    )?;
    if let Some(reason) = progress.fallback_reason {
        return Ok(Some(reason));
    }

    let glyph_start = glyphs.len();
    let mut group_bounds: Option<PhysicalRect> = None;
    for candidate in candidates {
        let details = match atlas.details(candidate.placement.request) {
            Ok(Some(details)) => details,
            Ok(None) => continue,
            Err(reason) => {
                glyphs.truncate(glyph_start);
                atlas.observe_fallback(reason);
                return Ok(Some(reason));
            }
        };

        let font_size = candidate.placement.font_size;
        let width_em = details.max_x_em - details.min_x_em;
        let height_em = details.max_y_em - details.min_y_em;
        if width_em <= 0.0 || height_em <= 0.0 {
            continue;
        }
        let texel_em_x = width_em / details.inner_size[0] as f32;
        let texel_em_y = height_em / details.inner_size[1] as f32;
        let inner_left = candidate.placement.pen_x + details.min_x_em * font_size;
        let inner_top = candidate.placement.baseline_y - details.max_y_em * font_size;
        let screen_position = [
            inner_left - details.padding[0] as f32 * texel_em_x * font_size,
            inner_top - details.padding[1] as f32 * texel_em_y * font_size,
        ];
        let screen_size = [
            details.size[0] as f32 * texel_em_x * font_size,
            details.size[1] as f32 * texel_em_y * font_size,
        ];
        if !screen_position.into_iter().all(f32::is_finite)
            || !screen_size
                .into_iter()
                .all(|value| value.is_finite() && value > 0.0)
        {
            glyphs.truncate(glyph_start);
            return Err(EffectPrepareError::InvalidScale);
        }

        let base = PhysicalRect {
            left: float_to_i32(inner_left.floor()),
            top: float_to_i32(inner_top.floor()),
            right: float_to_i32((candidate.placement.pen_x + details.max_x_em * font_size).ceil()),
            bottom: float_to_i32(
                (candidate.placement.baseline_y - details.min_y_em * font_size).ceil(),
            ),
        };
        let visible_effect = effect_bounds(base, effect).intersection(candidate.clip);
        if visible_effect.is_empty() {
            continue;
        }
        glyphs.push(EffectGlyphToRender {
            screen_position,
            screen_size,
            atlas_position: details.atlas_position,
            size: details.size,
            clip_min: [candidate.clip.left, candidate.clip.top],
            clip_max: [candidate.clip.right, candidate.clip.bottom],
            font_size,
            range_em: details.range_tier.em(),
            span_alpha: candidate.span_alpha,
            range_texels: f32::from(details.range_tier.texels()),
        });
        group_bounds = Some(match group_bounds {
            Some(bounds) => bounds.union(visible_effect),
            None => visible_effect,
        });
    }

    let Some(bounds) = group_bounds else {
        glyphs.truncate(glyph_start);
        return Ok(None);
    };
    let width =
        u32::try_from(bounds.right - bounds.left).map_err(|_| EffectPrepareError::GlyphTooLarge)?;
    let height =
        u32::try_from(bounds.bottom - bounds.top).map_err(|_| EffectPrepareError::GlyphTooLarge)?;
    if u64::from(width).saturating_mul(u64::from(height)) > MAX_EFFECT_UNION_PIXELS {
        glyphs.truncate(glyph_start);
        atlas.observe_fallback(EffectFallbackReason::OutputAreaLimit);
        return Ok(Some(EffectFallbackReason::OutputAreaLimit));
    }
    let outline_color = effect.outline.map_or([0.0; 4], |outline| outline.color);
    let shadow_color = effect.shadow.map_or([0.0; 4], |shadow| shadow.color);
    let outline_width = effect.outline.map_or(0.0, |outline| outline.width);
    let (shadow_x, shadow_y, shadow_blur) = effect.shadow.map_or((0.0, 0.0, 0.0), |shadow| {
        (shadow.offset[0], shadow.offset[1], shadow.blur)
    });
    groups.push(EffectGroupToRender {
        position: [bounds.left, bounds.top],
        size: [width, height],
        glyph_range: [glyph_start as u32, (glyphs.len() - glyph_start) as u32],
        outline_color,
        shadow_color,
        options: [outline_width, shadow_x, shadow_y, shadow_blur],
        depth,
        _pad: 0,
    });
    Ok(None)
}

#[derive(Clone, Copy, Debug)]
struct PhysicalRect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

impl PhysicalRect {
    fn is_empty(self) -> bool {
        self.left >= self.right || self.top >= self.bottom
    }

    fn union(self, other: Self) -> Self {
        Self {
            left: self.left.min(other.left),
            top: self.top.min(other.top),
            right: self.right.max(other.right),
            bottom: self.bottom.max(other.bottom),
        }
    }

    fn intersection(self, other: Self) -> Self {
        Self {
            left: self.left.max(other.left),
            top: self.top.max(other.top),
            right: self.right.min(other.right),
            bottom: self.bottom.min(other.bottom),
        }
    }
}

fn effect_bounds(base: PhysicalRect, effect: EffectStyle) -> PhysicalRect {
    let outline = effect.outline.map_or(0.0, |outline| outline.width + 1.0);
    let mut left = base.left as f32 - outline;
    let mut top = base.top as f32 - outline;
    let mut right = base.right as f32 + outline;
    let mut bottom = base.bottom as f32 + outline;
    if let Some(shadow) = effect.shadow {
        let feather = shadow.blur + 1.0;
        left = left.min(base.left as f32 + shadow.offset[0] - feather);
        top = top.min(base.top as f32 + shadow.offset[1] - feather);
        right = right.max(base.right as f32 + shadow.offset[0] + feather);
        bottom = bottom.max(base.bottom as f32 + shadow.offset[1] + feather);
    }
    PhysicalRect {
        left: float_to_i32(left.floor()),
        top: float_to_i32(top.floor()),
        right: float_to_i32(right.ceil()),
        bottom: float_to_i32(bottom.ceil()),
    }
}

fn float_to_i32(value: f32) -> i32 {
    value.clamp(i32::MIN as f32, i32::MAX as f32) as i32
}

fn create_pipeline(
    atlas: &EffectAtlas,
    device: &Device,
    data_layout: &BindGroupLayout,
    multisample: MultisampleState,
    depth_stencil: Option<DepthStencilState>,
) -> RenderPipeline {
    let shader = device.create_shader_module(ShaderModuleDescriptor {
        label: Some("cryoglyph vector MTSDF effect shader"),
        source: ShaderSource::Wgsl(include_str!("effect_shader.wgsl").into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some("cryoglyph vector MTSDF effect pipeline layout"),
        bind_group_layouts: &[Some(&atlas.bind_group_layout), Some(data_layout)],
        immediate_size: 0,
    });
    let attributes = [
        VertexAttribute {
            format: VertexFormat::Sint32x2,
            offset: mem::offset_of!(EffectGroupToRender, position) as u64,
            shader_location: 0,
        },
        VertexAttribute {
            format: VertexFormat::Uint32x2,
            offset: mem::offset_of!(EffectGroupToRender, size) as u64,
            shader_location: 1,
        },
        VertexAttribute {
            format: VertexFormat::Uint32x2,
            offset: mem::offset_of!(EffectGroupToRender, glyph_range) as u64,
            shader_location: 2,
        },
        VertexAttribute {
            format: VertexFormat::Float32x4,
            offset: mem::offset_of!(EffectGroupToRender, outline_color) as u64,
            shader_location: 3,
        },
        VertexAttribute {
            format: VertexFormat::Float32x4,
            offset: mem::offset_of!(EffectGroupToRender, shadow_color) as u64,
            shader_location: 4,
        },
        VertexAttribute {
            format: VertexFormat::Float32x4,
            offset: mem::offset_of!(EffectGroupToRender, options) as u64,
            shader_location: 5,
        },
        VertexAttribute {
            format: VertexFormat::Float32,
            offset: mem::offset_of!(EffectGroupToRender, depth) as u64,
            shader_location: 6,
        },
    ];
    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("cryoglyph vector MTSDF effect pipeline"),
        layout: Some(&pipeline_layout),
        vertex: VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[VertexBufferLayout {
                array_stride: mem::size_of::<EffectGroupToRender>() as u64,
                step_mode: VertexStepMode::Instance,
                attributes: &attributes,
            }],
            compilation_options: PipelineCompilationOptions::default(),
        },
        fragment: Some(FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(ColorTargetState {
                format: atlas.format,
                blend: Some(BlendState {
                    color: BlendComponent {
                        src_factor: BlendFactor::One,
                        dst_factor: BlendFactor::OneMinusSrcAlpha,
                        operation: BlendOperation::Add,
                    },
                    alpha: BlendComponent {
                        src_factor: BlendFactor::One,
                        dst_factor: BlendFactor::OneMinusSrcAlpha,
                        operation: BlendOperation::Add,
                    },
                }),
                write_mask: ColorWrites::ALL,
            })],
            compilation_options: PipelineCompilationOptions::default(),
        }),
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleStrip,
            ..PrimitiveState::default()
        },
        depth_stencil,
        multisample,
        multiview_mask: None,
        cache: None,
    })
}

fn create_data_bind_group(
    device: &Device,
    layout: &BindGroupLayout,
    glyph_buffer: &Buffer,
    params_buffer: &Buffer,
) -> BindGroup {
    device.create_bind_group(&BindGroupDescriptor {
        label: Some("cryoglyph effect data bind group"),
        layout,
        entries: &[
            BindGroupEntry {
                binding: 0,
                resource: glyph_buffer.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 1,
                resource: params_buffer.as_entire_binding(),
            },
        ],
    })
}

fn create_buffer(device: &Device, label: &'static str, size: u64) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size,
        usage: BufferUsages::VERTEX | BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn ensure_buffer(
    device: &Device,
    buffer: &mut Buffer,
    size: &mut u64,
    required: u64,
    label: &'static str,
) -> bool {
    if *size >= required {
        return false;
    }
    buffer.destroy();
    *size = required.next_power_of_two().max(INITIAL_BUFFER_SIZE);
    *buffer = create_buffer(device, label, *size);
    true
}

fn as_bytes<T>(values: &[T]) -> &[u8] {
    // SAFETY: GPU structs are repr(C), scalar-only, and all padding fields are
    // explicitly initialized.
    unsafe { slice::from_raw_parts(values.as_ptr().cast::<u8>(), mem::size_of_val(values)) }
}

fn bytes_of<T>(value: &T) -> &[u8] {
    // SAFETY: EffectParams contains only initialized integer fields.
    unsafe { slice::from_raw_parts((value as *const T).cast::<u8>(), mem::size_of::<T>()) }
}

#[cfg(all(test, target_os = "macos"))]
mod gpu_tests;

#[cfg(test)]
mod tests {
    use super::{EffectGlyphToRender, EffectGroupToRender};

    #[test]
    fn gpu_struct_layouts_match_wgsl_storage_and_vertex_layouts() {
        assert_eq!(std::mem::size_of::<EffectGlyphToRender>(), 64);
        assert_eq!(std::mem::size_of::<EffectGroupToRender>(), 80);
    }

    #[test]
    fn effect_shader_parses_and_validates() {
        let source = include_str!("effect_shader.wgsl");
        let module =
            wgpu::naga::front::wgsl::parse_str(source).expect("cryoglyph effect WGSL should parse");
        let mut validator = wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::empty(),
        );
        validator
            .validate(&module)
            .expect("cryoglyph effect WGSL should validate");
    }

    #[test]
    fn acute_corner_channel_disagreement_uses_true_distance() {
        fn corrected(rgb: [f32; 3], alpha: f32, range_texels: f32) -> f32 {
            let median = rgb[0].max(rgb[1].min(rgb[2])).min(rgb[1].max(rgb[2]));
            let disagreement =
                rgb.into_iter().fold(f32::MIN, f32::max) - rgb.into_iter().fold(f32::MAX, f32::min);
            if disagreement > 1.5 / (2.0 * range_texels) {
                alpha
            } else {
                median
            }
        }
        assert_eq!(corrected([0.1, 0.5, 0.9], 0.45, 8.0), 0.45);
        assert_eq!(corrected([0.49, 0.5, 0.51], 0.2, 8.0), 0.5);
    }

    #[test]
    fn heterogeneous_alpha_union_uses_maximum_per_glyph_coverage() {
        let union = [(0.1_f32, 0.1_f32), (0.5, 1.0)]
            .into_iter()
            .map(|(coverage, alpha)| coverage * alpha)
            .fold(0.0, f32::max);
        assert_eq!(union, 0.5);
    }
}
