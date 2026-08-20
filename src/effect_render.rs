use crate::effect_cache::physical_effect_glyph;
use crate::{
    EffectAtlas, EffectGroup, EffectPrepareError, EffectStyle, FontSystem, MAX_EFFECT_GLYPHS,
    RenderError, Resolution, SwashCache, TextArea, Viewport,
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
    screen_position: [i32; 2],
    atlas_position: [u32; 2],
    size: [u32; 2],
    clip_min: [i32; 2],
    clip_max: [i32; 2],
    span_alpha: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct EffectParams {
    screen_resolution: Resolution,
    _pad: [u32; 2],
}

/// Cumulative preparation/upload instrumentation for one effect renderer.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct EffectRendererStats {
    /// Number of calls to `prepare` or `prepare_group`.
    pub prepare_calls: u64,
    /// Successful per-frame group/glyph descriptor buffer writes.
    pub descriptor_write_calls: u64,
    /// Total bytes written to group/glyph descriptor buffers.
    pub descriptor_bytes: u64,
    /// Groups in the most recently prepared batch.
    pub prepared_groups: u32,
    /// Glyph descriptors in the most recently prepared batch.
    pub prepared_glyphs: u32,
    /// Preparation calls that returned a recoverable fallback error.
    pub failures: u64,
}

/// Renders bounded groups of physical-size SDF glyphs as one union quad each.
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
    /// Creates a reusable effect renderer without touching the native text
    /// renderer or its mask/color pipelines.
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

    /// Returns cumulative descriptor preparation instrumentation.
    pub fn stats(&self) -> EffectRendererStats {
        self.stats
    }

    /// Prepares multiple effect unions as one draw batch.
    pub fn prepare<'a>(
        &mut self,
        device: &Device,
        queue: &Queue,
        _encoder: &mut CommandEncoder,
        font_system: &mut FontSystem,
        atlas: &mut EffectAtlas,
        viewport: &Viewport,
        groups: impl IntoIterator<Item = EffectGroup<'a>>,
        cache: &mut SwashCache,
    ) -> Result<(), EffectPrepareError> {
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
                prepare_one_group(
                    device,
                    queue,
                    font_system,
                    atlas,
                    viewport,
                    text_areas,
                    effect,
                    depth,
                    cache,
                    &mut prepared_groups,
                    &mut prepared_glyphs,
                )?;
            }
            Ok(())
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

    /// Convenience wrapper that prepares one union from any number of
    /// independently positioned text areas.
    pub fn prepare_group<'a>(
        &mut self,
        device: &Device,
        queue: &Queue,
        _encoder: &mut CommandEncoder,
        font_system: &mut FontSystem,
        atlas: &mut EffectAtlas,
        viewport: &Viewport,
        text_areas: impl IntoIterator<Item = TextArea<'a>>,
        effect: EffectStyle,
        cache: &mut SwashCache,
    ) -> Result<(), EffectPrepareError> {
        self.stats.prepare_calls = self.stats.prepare_calls.saturating_add(1);
        self.groups_to_render = 0;

        let mut prepared_groups = mem::take(&mut self.groups);
        prepared_groups.clear();
        let mut prepared_glyphs = mem::take(&mut self.glyphs);
        prepared_glyphs.clear();
        let result = prepare_one_group(
            device,
            queue,
            font_system,
            atlas,
            viewport,
            text_areas,
            effect,
            0.0,
            cache,
            &mut prepared_groups,
            &mut prepared_glyphs,
        );

        self.finish_prepare(
            device,
            queue,
            viewport,
            prepared_groups,
            prepared_glyphs,
            result,
        )
    }

    /// Renders the effect groups most recently provided to `prepare`.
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
        result: Result<(), EffectPrepareError>,
    ) -> Result<(), EffectPrepareError> {
        if let Err(error) = result {
            prepared_groups.clear();
            prepared_glyphs.clear();
            self.groups = prepared_groups;
            self.glyphs = prepared_glyphs;
            self.stats.prepared_groups = 0;
            self.stats.prepared_glyphs = 0;
            self.stats.failures = self.stats.failures.saturating_add(1);
            return Err(error);
        }

        self.groups = prepared_groups;
        self.glyphs = prepared_glyphs;
        self.prepared_resolution = viewport.resolution();
        self.stats.prepared_groups = self.groups.len() as u32;
        self.stats.prepared_glyphs = self.glyphs.len() as u32;

        if self.groups.is_empty() {
            return Ok(());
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
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn prepare_one_group<'a>(
    device: &Device,
    queue: &Queue,
    font_system: &mut FontSystem,
    atlas: &mut EffectAtlas,
    viewport: &Viewport,
    text_areas: impl IntoIterator<Item = TextArea<'a>>,
    effect: EffectStyle,
    depth: f32,
    cache: &mut SwashCache,
    groups: &mut Vec<EffectGroupToRender>,
    glyphs: &mut Vec<EffectGlyphToRender>,
) -> Result<(), EffectPrepareError> {
    let spread = effect.distance_spread()?;
    let effect = effect.normalized();
    if !depth.is_finite() {
        return Err(EffectPrepareError::InvalidEffect);
    }
    if effect == EffectStyle::default() {
        return Ok(());
    }
    let glyph_start = glyphs.len();
    let mut group_bounds: Option<PhysicalRect> = None;
    let resolution = viewport.resolution();
    let screen_right = i32::try_from(resolution.width).unwrap_or(i32::MAX);
    let screen_bottom = i32::try_from(resolution.height).unwrap_or(i32::MAX);

    for text_area in text_areas {
        if !text_area.scale.is_finite() || text_area.scale <= 0.0 {
            glyphs.truncate(glyph_start);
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
                let (physical_glyph, cache_key) = physical_effect_glyph(
                    glyph,
                    (text_area.left, text_area.top),
                    text_area.scale,
                    spread,
                );
                let Some(details) = atlas.get_or_insert(
                    device,
                    queue,
                    font_system,
                    cache,
                    cache_key.cache_key,
                    cache_key.spread,
                )?
                else {
                    continue;
                };

                let color = glyph.color_opt.unwrap_or(text_area.default_color);
                let span_alpha = ((color.0 >> 24) & 0xff) as f32 / 255.0;
                if span_alpha == 0.0 {
                    continue;
                }
                let base_x = physical_glyph.x.saturating_add(details.left);
                let line_y = (run.line_y * text_area.scale)
                    .round()
                    .clamp(i32::MIN as f32, i32::MAX as f32) as i32;
                let base_y = line_y
                    .saturating_add(physical_glyph.y)
                    .saturating_sub(details.top);
                let base = PhysicalRect {
                    left: base_x,
                    top: base_y,
                    right: base_x.saturating_add(details.image_size[0] as i32),
                    bottom: base_y.saturating_add(details.image_size[1] as i32),
                };
                let visible_effect = effect_bounds(base, effect).intersection(clip);
                if visible_effect.is_empty() {
                    continue;
                }

                let group_glyphs = glyphs.len() - glyph_start;
                if group_glyphs == MAX_EFFECT_GLYPHS {
                    glyphs.truncate(glyph_start);
                    return Err(EffectPrepareError::TooManyGlyphs {
                        glyphs: group_glyphs + 1,
                        max: MAX_EFFECT_GLYPHS,
                    });
                }
                let spread_i32 = i32::from(details.spread);
                glyphs.push(EffectGlyphToRender {
                    screen_position: [
                        base_x.saturating_sub(spread_i32),
                        base_y.saturating_sub(spread_i32),
                    ],
                    atlas_position: details.atlas_position,
                    size: details.padded_size,
                    clip_min: [clip.left, clip.top],
                    clip_max: [clip.right, clip.bottom],
                    span_alpha,
                    _pad: 0,
                });
                group_bounds = Some(match group_bounds {
                    Some(bounds) => bounds.union(visible_effect),
                    None => visible_effect,
                });
            }
        }
    }

    let Some(bounds) = group_bounds else {
        glyphs.truncate(glyph_start);
        return Ok(());
    };
    let width =
        u32::try_from(bounds.right - bounds.left).map_err(|_| EffectPrepareError::GlyphTooLarge)?;
    let height =
        u32::try_from(bounds.bottom - bounds.top).map_err(|_| EffectPrepareError::GlyphTooLarge)?;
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
    Ok(())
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
        label: Some("cryoglyph effect shader"),
        source: ShaderSource::Wgsl(include_str!("effect_shader.wgsl").into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some("cryoglyph effect pipeline layout"),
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
        label: Some("cryoglyph effect pipeline"),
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
    // SAFETY: the GPU structs are `repr(C)`, contain only integer/float
    // scalars, and every padding field is explicitly initialized.
    unsafe { slice::from_raw_parts(values.as_ptr().cast::<u8>(), mem::size_of_val(values)) }
}

#[cfg(all(test, target_os = "macos"))]
mod gpu_tests;

fn bytes_of<T>(value: &T) -> &[u8] {
    // SAFETY: `EffectParams` contains only initialized integer fields.
    unsafe { slice::from_raw_parts((value as *const T).cast::<u8>(), mem::size_of::<T>()) }
}

#[cfg(test)]
mod tests {
    use super::{EffectGlyphToRender, EffectGroupToRender};

    #[test]
    fn gpu_struct_layouts_match_wgsl_storage_and_vertex_layouts() {
        assert_eq!(std::mem::size_of::<EffectGlyphToRender>(), 48);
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
    fn heterogeneous_alpha_union_uses_maximum_per_glyph_coverage() {
        fn smoothstep(edge_0: f32, edge_1: f32, value: f32) -> f32 {
            let t = ((value - edge_0) / (edge_1 - edge_0)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        }
        fn union_coverage(samples: &[(f32, f32)], edge_0: f32, edge_1: f32) -> f32 {
            samples
                .iter()
                .map(|(distance, alpha)| alpha * (1.0 - smoothstep(edge_0, edge_1, *distance)))
                .fold(0.0, f32::max)
        }

        // Selecting only the minimum-distance glyph would produce 0.1. The
        // farther opaque glyph contributes 0.5 and must win the alpha union.
        assert_eq!(union_coverage(&[(-1.0, 0.1), (0.0, 1.0)], -0.5, 0.5), 0.5);
        // With equal alpha, maximum monotonic coverage is equivalent to
        // choosing the minimum distance.
        assert_eq!(
            union_coverage(&[(-0.25, 0.5), (0.25, 0.5)], -0.5, 0.5),
            0.421875
        );
    }
}
