use super::super::effect_atlas::glyph_sdf_for_test;
use super::{EffectGlyphToRender, EffectGroupToRender};
use crate::{
    Attrs, Buffer as TextBuffer, Cache, CacheKey, Color, EffectAtlas, EffectGroup, EffectOutline,
    EffectRenderer, EffectShadow, EffectStyle, Family, FontSystem, Metrics, Resolution, Shaping,
    SwashCache, TextArea, TextBounds, Viewport, Weight, fontdb,
};
use std::{path::PathBuf, sync::mpsc};
use wgpu::{
    AdapterInfo, Backends, BufferDescriptor, BufferUsages, COPY_BYTES_PER_ROW_ALIGNMENT,
    CommandEncoderDescriptor, DeviceDescriptor, ErrorFilter, Extent3d, Instance,
    InstanceDescriptor, LoadOp, MapMode, MultisampleState, Operations, Origin3d, PollType,
    RenderPassColorAttachment, RenderPassDescriptor, RequestAdapterOptions, StoreOp,
    TexelCopyBufferInfo, TexelCopyBufferLayout, TexelCopyTextureInfo, TextureAspect,
    TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureViewDescriptor,
};

const INTER_BOLD: &[u8] = include_bytes!("../../examples/Inter-Bold.ttf");

#[derive(Debug)]
struct ExpectedAtlasEntry {
    atlas_position: [u32; 2],
    size: [u32; 2],
    distance: Vec<f32>,
    inserted_generation: u64,
}

#[test]
#[ignore = "requires an explicitly requested native Metal adapter"]
fn effect_gpu_metal_corpus() {
    // Opt in with:
    // cargo test --lib effect_gpu_metal_corpus -- --ignored --nocapture
    pollster::block_on(async {
        let (device, queue, adapter_info) = metal_device().await;
        let validation = device.push_error_scope(ErrorFilter::Validation);
        let mut font_system = deterministic_font_system();
        let base_key = glyph_key(&mut font_system, "8", 42.0);
        let mut upload_cache = SwashCache::new();
        let mut oracle_cache = SwashCache::new();
        let mut atlas = EffectAtlas::new(&device, wgpu::TextureFormat::Rgba8Unorm);
        let spread = 16;
        let mut entries = Vec::new();

        insert_expected_entry(
            &device,
            &queue,
            &mut font_system,
            &mut atlas,
            &mut upload_cache,
            &mut oracle_cache,
            base_key,
            spread,
            &mut entries,
        );

        let initial_generation = atlas.stats().texture_generation;
        let mut entries_after_growth = 0;
        for index in 0..96_u32 {
            let font_size = 32.0 + 4.0 * (index / 4) as f32;
            let fraction = 0.25 * (index % 4) as f32;
            let (key, _, _) = CacheKey::new(
                base_key.font_id,
                base_key.glyph_id,
                font_size,
                (fraction, 0.75 - fraction),
                base_key.font_weight,
                base_key.flags,
            );
            insert_expected_entry(
                &device,
                &queue,
                &mut font_system,
                &mut atlas,
                &mut upload_cache,
                &mut oracle_cache,
                key,
                spread,
                &mut entries,
            );
            if atlas.stats().texture_generation > initial_generation {
                entries_after_growth += 1;
                if entries_after_growth == 4 {
                    break;
                }
            }
        }

        let stats = atlas.stats();
        assert_eq!(stats.texture_generation, initial_generation + 1);
        assert_eq!(stats.atlas_size, 512);
        assert!(
            entries
                .iter()
                .any(|entry| { entry.inserted_generation == initial_generation })
        );
        assert!(
            entries
                .iter()
                .any(|entry| { entry.inserted_generation == initial_generation + 1 })
        );

        let (atlas_bytes, bytes_per_row) = read_texture(
            &device,
            &queue,
            atlas.texture_for_test(),
            stats.atlas_size,
            stats.atlas_size,
            4,
        );
        let mut compared_texels = 0_usize;
        for entry in &entries {
            for y in 0..entry.size[1] {
                for x in 0..entry.size[0] {
                    let atlas_x = entry.atlas_position[0] + x;
                    let atlas_y = entry.atlas_position[1] + y;
                    let offset = atlas_y as usize * bytes_per_row as usize + atlas_x as usize * 4;
                    let actual = u32::from_le_bytes(
                        atlas_bytes[offset..offset + 4]
                            .try_into()
                            .expect("one R32Float texel"),
                    );
                    let expected = entry.distance[(y * entry.size[0] + x) as usize].to_bits();
                    assert_eq!(
                        actual, expected,
                        "atlas mismatch at ({atlas_x}, {atlas_y}) in {:?}",
                        entry.atlas_position
                    );
                    compared_texels += 1;
                }
            }
        }

        let shader_report = run_shader_corpus(&device, &queue, &mut font_system);
        write_manifest(
            &adapter_info,
            &format!(
                "test=effect_gpu_metal_corpus\n\
                 atlas_size={}\n\
                 texture_generation={}\n\
                 entries={}\n\
                 compared_texels={}\n\
                 shader_cases={}\n\
                 shader_max_lsb={}\n\
                 shader_rms_lsb={:.6}\n\
                 shader_channels_over_2={}\n\
                 shader_tolerance_lsb={}\n\
                 output_format=Rgba8Unorm\n\
                 output_size={}x{}\n\
                 font=Inter-Bold.ttf\n\
                 cases={}\n",
                stats.atlas_size,
                stats.texture_generation,
                entries.len(),
                compared_texels,
                shader_report.case_names.len(),
                shader_report.max_error,
                shader_report.rms_error,
                shader_report.channels_over_tolerance,
                OUTPUT_TOLERANCE,
                SHEET_WIDTH,
                SHEET_HEIGHT,
                shader_report.case_names.join(","),
            ),
        );

        let validation_error = validation.pop().await;
        assert!(
            validation_error.is_none(),
            "wgpu validation error: {validation_error:?}"
        );
        eprintln!(
            "Metal corpus passed: {compared_texels} bit-exact atlas texels, {} shader cases, max {} LSB, RMS {:.6}; artifacts: {}",
            shader_report.case_names.len(),
            shader_report.max_error,
            shader_report.rms_error,
            artifact_directory().display(),
        );
    });
}

const CELL_WIDTH: u32 = 256;
const CELL_HEIGHT: u32 = 192;
const SHEET_COLUMNS: u32 = 4;
const SHEET_WIDTH: u32 = CELL_WIDTH * SHEET_COLUMNS;
const SHEET_HEIGHT: u32 = CELL_HEIGHT * 4;
const OUTPUT_TOLERANCE: u8 = 2;
const FAR_DISTANCE: f32 = 1.0e6;

#[derive(Clone, Copy)]
struct AreaSpec {
    left: f32,
    top: f32,
    scale: f32,
    alpha: u8,
    font_size: f32,
    clip: Option<[i32; 4]>,
}

impl AreaSpec {
    const fn new(left: f32, top: f32) -> Self {
        Self {
            left,
            top,
            scale: 1.0,
            alpha: u8::MAX,
            font_size: 42.0,
            clip: None,
        }
    }

    const fn with_scale(mut self, scale: f32) -> Self {
        self.scale = scale;
        self
    }

    const fn with_alpha(mut self, alpha: u8) -> Self {
        self.alpha = alpha;
        self
    }

    const fn with_font_size(mut self, font_size: f32) -> Self {
        self.font_size = font_size;
        self
    }

    const fn with_clip(mut self, clip: [i32; 4]) -> Self {
        self.clip = Some(clip);
        self
    }
}

struct CaseSpec {
    name: &'static str,
    areas: Vec<AreaSpec>,
    effect: EffectStyle,
}

struct ShaderReport {
    case_names: Vec<&'static str>,
    max_error: u8,
    rms_error: f64,
    channels_over_tolerance: usize,
}

fn run_shader_corpus(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    font_system: &mut FontSystem,
) -> ShaderReport {
    let cases = shader_cases();
    assert!(cases.len() <= (SHEET_COLUMNS * 4) as usize);
    let cache = Cache::new(device);
    let mut viewport = Viewport::new(device, &cache);
    viewport.update(
        queue,
        Resolution {
            width: SHEET_WIDTH,
            height: SHEET_HEIGHT,
        },
    );
    let mut atlas = EffectAtlas::new(device, TextureFormat::Rgba8Unorm);
    let mut renderer = EffectRenderer::new(&atlas, device, MultisampleState::default(), None);
    let mut swash_cache = SwashCache::new();

    let mut buffers = Vec::new();
    let mut buffer_ranges = Vec::new();
    for case in &cases {
        let start = buffers.len();
        for area in &case.areas {
            let mut buffer = TextBuffer::new(
                font_system,
                Metrics::new(area.font_size, area.font_size * 1.25),
            );
            buffer.set_size(Some(CELL_WIDTH as f32), Some(CELL_HEIGHT as f32));
            buffer.set_text(
                "8",
                &Attrs::new().family(Family::SansSerif).weight(Weight::BOLD),
                Shaping::Advanced,
                None,
            );
            buffer.shape_until_scroll(font_system, false);
            assert_eq!(buffer.layout_runs().flat_map(|run| run.glyphs).count(), 1);
            buffers.push(buffer);
        }
        buffer_ranges.push(start..buffers.len());
    }

    let mut groups = Vec::with_capacity(cases.len());
    for (case_index, case) in cases.iter().enumerate() {
        let cell_x = (case_index as u32 % SHEET_COLUMNS) * CELL_WIDTH;
        let cell_y = (case_index as u32 / SHEET_COLUMNS) * CELL_HEIGHT;
        let text_areas = buffers[buffer_ranges[case_index].clone()]
            .iter()
            .zip(&case.areas)
            .map(|(buffer, area)| {
                let clip = area
                    .clip
                    .unwrap_or([0, 0, CELL_WIDTH as i32, CELL_HEIGHT as i32]);
                TextArea {
                    text: buffer.layout_runs(),
                    left: cell_x as f32 + area.left,
                    top: cell_y as f32 + area.top,
                    scale: area.scale,
                    bounds: TextBounds {
                        left: cell_x as i32 + clip[0],
                        top: cell_y as i32 + clip[1],
                        right: cell_x as i32 + clip[2],
                        bottom: cell_y as i32 + clip[3],
                    },
                    default_color: Color::rgba(u8::MAX, u8::MAX, u8::MAX, area.alpha),
                }
            })
            .collect();
        groups.push(EffectGroup {
            text_areas,
            effect: case.effect,
            depth: 0.0,
        });
    }

    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("cryoglyph effect Metal corpus encoder"),
    });
    renderer
        .prepare(
            device,
            queue,
            &mut encoder,
            font_system,
            &mut atlas,
            &viewport,
            groups,
            &mut swash_cache,
        )
        .expect("Metal corpus preparation should succeed");
    assert_eq!(renderer.groups.len(), cases.len());
    assert!(renderer.glyphs.len() > 8);

    let atlas_size = atlas.stats().atlas_size;
    let (atlas_bytes, atlas_bytes_per_row) = read_texture(
        device,
        queue,
        atlas.texture_for_test(),
        atlas_size,
        atlas_size,
        4,
    );
    let output = device.create_texture(&TextureDescriptor {
        label: Some("cryoglyph effect Metal corpus output"),
        size: Extent3d {
            width: SHEET_WIDTH,
            height: SHEET_HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = output.create_view(&TextureViewDescriptor::default());
    {
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("cryoglyph effect Metal corpus pass"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        renderer
            .render(&atlas, &viewport, &mut pass)
            .expect("prepared effect batch should render");
    }
    queue.submit([encoder.finish()]);
    let (actual, actual_bytes_per_row) =
        read_texture(device, queue, &output, SHEET_WIDTH, SHEET_HEIGHT, 4);
    let expected = mirror_shader(
        &renderer.groups,
        &renderer.glyphs,
        &atlas_bytes,
        atlas_bytes_per_row,
    );

    let directory = artifact_directory();
    std::fs::create_dir_all(&directory).expect("create Metal corpus artifact directory");
    write_ppm(
        directory.join("shader-gpu.ppm"),
        &actual,
        actual_bytes_per_row,
    );
    write_ppm(directory.join("shader-cpu.ppm"), &expected, SHEET_WIDTH * 4);

    let mut max_error = 0_u8;
    let mut sum_squared = 0_f64;
    let mut channels_over_tolerance = 0_usize;
    for y in 0..SHEET_HEIGHT {
        for x in 0..SHEET_WIDTH {
            let actual_offset = (y * actual_bytes_per_row + x * 4) as usize;
            let expected_offset = ((y * SHEET_WIDTH + x) * 4) as usize;
            let actual_pixel = &actual[actual_offset..actual_offset + 4];
            let expected_pixel = &expected[expected_offset..expected_offset + 4];
            if expected_pixel == [0, 0, 0, 0] {
                assert_eq!(
                    actual_pixel, expected_pixel,
                    "unexpected coverage at ({x}, {y})"
                );
            }
            for channel in 0..4 {
                let error = actual_pixel[channel].abs_diff(expected_pixel[channel]);
                max_error = max_error.max(error);
                sum_squared += f64::from(error).powi(2);
                if error > OUTPUT_TOLERANCE {
                    channels_over_tolerance += 1;
                }
            }
        }
    }
    let channel_count = f64::from(SHEET_WIDTH) * f64::from(SHEET_HEIGHT) * 4.0;
    let rms_error = (sum_squared / channel_count).sqrt();

    assert_cells_equal(&actual, actual_bytes_per_row, 0, 1);
    let heterogeneous_max_alpha = cell_max_alpha(&actual, actual_bytes_per_row, 3);
    assert!(
        (189..=193).contains(&heterogeneous_max_alpha),
        "heterogeneous exact union should select 191/255, got {heterogeneous_max_alpha}/255"
    );
    assert_clip_is_exact(&actual, actual_bytes_per_row, 5, [88, 54, 124, 108]);
    assert_eq!(
        channels_over_tolerance,
        0,
        "shader mirror exceeded {OUTPUT_TOLERANCE} LSB: max {max_error}, RMS {rms_error:.6}; see {}",
        directory.display()
    );
    assert!(max_error <= OUTPUT_TOLERANCE);

    ShaderReport {
        case_names: cases.into_iter().map(|case| case.name).collect(),
        max_error,
        rms_error,
        channels_over_tolerance,
    }
}

fn shader_cases() -> Vec<CaseSpec> {
    let combined = EffectStyle {
        outline: Some(EffectOutline {
            color: [0.9, 0.2, 0.1, 0.85],
            width: 3.0,
        }),
        shadow: Some(EffectShadow {
            color: [0.1, 0.3, 0.95, 0.65],
            offset: [5.25, 3.5],
            blur: 4.5,
        }),
    };
    let outline = |width, color| EffectStyle {
        outline: Some(EffectOutline { color, width }),
        shadow: None,
    };
    let shadow = |offset, blur, color| EffectStyle {
        outline: None,
        shadow: Some(EffectShadow {
            color,
            offset,
            blur,
        }),
    };
    let scale_effect = EffectStyle {
        outline: Some(EffectOutline {
            color: [0.15, 0.9, 0.3, 0.8],
            width: 2.25,
        }),
        shadow: Some(EffectShadow {
            color: [0.2, 0.1, 0.8, 0.55],
            offset: [-2.5, 3.25],
            blur: 3.5,
        }),
    };

    vec![
        CaseSpec {
            name: "single-baseline",
            areas: vec![AreaSpec::new(76.125, 54.375)],
            effect: combined,
        },
        CaseSpec {
            name: "duplicate-union",
            areas: vec![AreaSpec::new(76.125, 54.375), AreaSpec::new(76.125, 54.375)],
            effect: combined,
        },
        CaseSpec {
            name: "partial-union",
            areas: vec![AreaSpec::new(70.125, 54.375), AreaSpec::new(84.125, 58.375)],
            effect: combined,
        },
        CaseSpec {
            name: "heterogeneous-exact",
            areas: vec![
                AreaSpec::new(76.125, 54.375).with_alpha(64),
                AreaSpec::new(76.125, 54.375).with_alpha(191),
            ],
            effect: outline(2.0, [1.0, 1.0, 1.0, 1.0]),
        },
        CaseSpec {
            name: "heterogeneous-partial",
            areas: vec![
                AreaSpec::new(70.125, 54.375).with_alpha(48),
                AreaSpec::new(78.125, 56.375).with_alpha(255),
            ],
            effect: outline(1.25, [0.9, 0.7, 0.15, 0.9]),
        },
        CaseSpec {
            name: "strict-clip",
            areas: vec![AreaSpec::new(72.125, 48.375).with_clip([88, 54, 124, 108])],
            effect: EffectStyle {
                outline: Some(EffectOutline {
                    color: [0.95, 0.8, 0.1, 0.9],
                    width: 7.9,
                }),
                shadow: Some(EffectShadow {
                    color: [0.1, 0.8, 0.9, 0.7],
                    offset: [6.0, 5.0],
                    blur: 4.0,
                }),
            },
        },
        CaseSpec {
            name: "negative-offset",
            areas: vec![AreaSpec::new(88.125, 62.375)],
            effect: shadow([-12.25, -7.5], 4.5, [0.1, 0.9, 0.55, 0.8]),
        },
        CaseSpec {
            name: "zero-blur",
            areas: vec![AreaSpec::new(76.125, 54.375)],
            effect: shadow([9.0, 5.0], 0.0, [0.95, 0.1, 0.8, 0.75]),
        },
        CaseSpec {
            name: "wide-blur",
            areas: vec![AreaSpec::new(76.125, 54.375)],
            effect: shadow([2.0, -3.0], 7.9, [0.1, 0.45, 0.95, 0.75]),
        },
        CaseSpec {
            name: "scale-1.0",
            areas: vec![AreaSpec::new(70.125, 50.375).with_font_size(30.0)],
            effect: scale_effect,
        },
        CaseSpec {
            name: "scale-1.25",
            areas: vec![
                AreaSpec::new(70.375, 50.625)
                    .with_font_size(30.0)
                    .with_scale(1.25),
            ],
            effect: scale_effect,
        },
        CaseSpec {
            name: "scale-1.5",
            areas: vec![
                AreaSpec::new(70.625, 50.125)
                    .with_font_size(30.0)
                    .with_scale(1.5),
            ],
            effect: scale_effect,
        },
        CaseSpec {
            name: "scale-2.0",
            areas: vec![
                AreaSpec::new(70.375, 44.625)
                    .with_font_size(30.0)
                    .with_scale(2.0),
            ],
            effect: scale_effect,
        },
    ]
}

fn mirror_shader(
    groups: &[EffectGroupToRender],
    glyphs: &[EffectGlyphToRender],
    atlas: &[u8],
    atlas_bytes_per_row: u32,
) -> Vec<u8> {
    let mut target = vec![[0.0_f32; 4]; (SHEET_WIDTH * SHEET_HEIGHT) as usize];
    for group in groups {
        let left = group.position[0].max(0) as u32;
        let top = group.position[1].max(0) as u32;
        let right = group.position[0]
            .saturating_add(group.size[0] as i32)
            .clamp(0, SHEET_WIDTH as i32) as u32;
        let bottom = group.position[1]
            .saturating_add(group.size[1] as i32)
            .clamp(0, SHEET_HEIGHT as i32) as u32;
        for y in top..bottom {
            for x in left..right {
                let output_position = [x as f32 + 0.5, y as f32 + 0.5];
                let outline_coverage = group_coverage(
                    output_position,
                    output_position,
                    group,
                    glyphs,
                    atlas,
                    atlas_bytes_per_row,
                    group.options[0] - 0.5,
                    group.options[0] + 0.5,
                );
                let shadow_position = [
                    output_position[0] - group.options[1],
                    output_position[1] - group.options[2],
                ];
                let shadow_feather = group.options[3].max(0.5);
                let shadow_coverage = group_coverage(
                    shadow_position,
                    output_position,
                    group,
                    glyphs,
                    atlas,
                    atlas_bytes_per_row,
                    -shadow_feather,
                    shadow_feather,
                );
                let result = over(
                    over([0.0; 4], group.shadow_color, shadow_coverage),
                    group.outline_color,
                    outline_coverage,
                );
                let pixel = &mut target[(y * SHEET_WIDTH + x) as usize];
                let inverse_alpha = 1.0 - result[3];
                for channel in 0..4 {
                    pixel[channel] = result[channel] + pixel[channel] * inverse_alpha;
                }
            }
        }
    }

    target
        .into_iter()
        .flat_map(|pixel| pixel.map(unorm8))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn group_coverage(
    sample_position: [f32; 2],
    output_position: [f32; 2],
    group: &EffectGroupToRender,
    glyphs: &[EffectGlyphToRender],
    atlas: &[u8],
    atlas_bytes_per_row: u32,
    edge_0: f32,
    edge_1: f32,
) -> f32 {
    let start = group.glyph_range[0] as usize;
    let end = start + group.glyph_range[1] as usize;
    glyphs[start..end]
        .iter()
        .map(|glyph| {
            let distance = sample_glyph_distance(
                glyph,
                sample_position,
                output_position,
                atlas,
                atlas_bytes_per_row,
            );
            glyph.span_alpha * (1.0 - smoothstep(edge_0, edge_1, distance))
        })
        .fold(0.0, f32::max)
}

fn sample_glyph_distance(
    glyph: &EffectGlyphToRender,
    sample_position: [f32; 2],
    output_position: [f32; 2],
    atlas: &[u8],
    atlas_bytes_per_row: u32,
) -> f32 {
    if output_position[0] < glyph.clip_min[0] as f32
        || output_position[1] < glyph.clip_min[1] as f32
        || output_position[0] >= glyph.clip_max[0] as f32
        || output_position[1] >= glyph.clip_max[1] as f32
    {
        return FAR_DISTANCE;
    }
    let centered = [
        sample_position[0] - glyph.screen_position[0] as f32 - 0.5,
        sample_position[1] - glyph.screen_position[1] as f32 - 0.5,
    ];
    let base = [centered[0].floor() as i32, centered[1].floor() as i32];
    let fraction = [centered[0] - base[0] as f32, centered[1] - base[1] as f32];
    let top = mix(
        fetch_glyph_distance(glyph, base, atlas, atlas_bytes_per_row),
        fetch_glyph_distance(glyph, [base[0] + 1, base[1]], atlas, atlas_bytes_per_row),
        fraction[0],
    );
    let bottom = mix(
        fetch_glyph_distance(glyph, [base[0], base[1] + 1], atlas, atlas_bytes_per_row),
        fetch_glyph_distance(
            glyph,
            [base[0] + 1, base[1] + 1],
            atlas,
            atlas_bytes_per_row,
        ),
        fraction[0],
    );
    mix(top, bottom, fraction[1])
}

fn fetch_glyph_distance(
    glyph: &EffectGlyphToRender,
    texel: [i32; 2],
    atlas: &[u8],
    atlas_bytes_per_row: u32,
) -> f32 {
    if texel[0] < 0
        || texel[1] < 0
        || texel[0] >= glyph.size[0] as i32
        || texel[1] >= glyph.size[1] as i32
    {
        return FAR_DISTANCE;
    }
    let atlas_x = glyph.atlas_position[0] + texel[0] as u32;
    let atlas_y = glyph.atlas_position[1] + texel[1] as u32;
    let offset = (atlas_y * atlas_bytes_per_row + atlas_x * 4) as usize;
    f32::from_bits(u32::from_le_bytes(
        atlas[offset..offset + 4]
            .try_into()
            .expect("one R32Float atlas texel"),
    ))
}

fn smoothstep(edge_0: f32, edge_1: f32, value: f32) -> f32 {
    let t = ((value - edge_0) / (edge_1 - edge_0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a * (1.0 - t) + b * t
}

fn over(under: [f32; 4], color: [f32; 4], coverage: f32) -> [f32; 4] {
    let color = color.map(|component| component.clamp(0.0, 1.0));
    let alpha = (color[3] * coverage).clamp(0.0, 1.0);
    [
        color[0] * alpha + under[0] * (1.0 - alpha),
        color[1] * alpha + under[1] * (1.0 - alpha),
        color[2] * alpha + under[2] * (1.0 - alpha),
        alpha + under[3] * (1.0 - alpha),
    ]
}

fn unorm8(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn assert_cells_equal(actual: &[u8], bytes_per_row: u32, left_case: usize, right_case: usize) {
    for y in 0..CELL_HEIGHT {
        for x in 0..CELL_WIDTH {
            let left = cell_pixel_offset(bytes_per_row, left_case, x, y);
            let right = cell_pixel_offset(bytes_per_row, right_case, x, y);
            assert_eq!(
                &actual[left..left + 4],
                &actual[right..right + 4],
                "exact duplicate changed union output at cell pixel ({x}, {y})"
            );
        }
    }
}

fn cell_max_alpha(actual: &[u8], bytes_per_row: u32, case_index: usize) -> u8 {
    (0..CELL_HEIGHT)
        .flat_map(|y| {
            (0..CELL_WIDTH).map(move |x| cell_pixel_offset(bytes_per_row, case_index, x, y))
        })
        .map(|offset| actual[offset + 3])
        .max()
        .unwrap_or(0)
}

fn assert_clip_is_exact(actual: &[u8], bytes_per_row: u32, case_index: usize, clip: [u32; 4]) {
    for y in 0..CELL_HEIGHT {
        for x in 0..CELL_WIDTH {
            if x < clip[0] || y < clip[1] || x >= clip[2] || y >= clip[3] {
                let offset = cell_pixel_offset(bytes_per_row, case_index, x, y);
                assert_eq!(
                    &actual[offset..offset + 4],
                    &[0, 0, 0, 0],
                    "clip leaked at cell pixel ({x}, {y})"
                );
            }
        }
    }
}

fn cell_pixel_offset(bytes_per_row: u32, case_index: usize, x: u32, y: u32) -> usize {
    let cell_x = case_index as u32 % SHEET_COLUMNS;
    let cell_y = case_index as u32 / SHEET_COLUMNS;
    ((cell_y * CELL_HEIGHT + y) * bytes_per_row + (cell_x * CELL_WIDTH + x) * 4) as usize
}

fn write_ppm(path: PathBuf, pixels: &[u8], bytes_per_row: u32) {
    let mut ppm = format!("P6\n{} {}\n255\n", SHEET_WIDTH, SHEET_HEIGHT).into_bytes();
    ppm.reserve((SHEET_WIDTH * SHEET_HEIGHT * 3) as usize);
    for y in 0..SHEET_HEIGHT {
        for x in 0..SHEET_WIDTH {
            let offset = (y * bytes_per_row + x * 4) as usize;
            ppm.extend_from_slice(&pixels[offset..offset + 3]);
        }
    }
    std::fs::write(path, ppm).expect("write Metal corpus PPM");
}

#[allow(clippy::too_many_arguments)]
fn insert_expected_entry(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    font_system: &mut FontSystem,
    atlas: &mut EffectAtlas,
    upload_cache: &mut SwashCache,
    oracle_cache: &mut SwashCache,
    key: CacheKey,
    spread: u16,
    entries: &mut Vec<ExpectedAtlasEntry>,
) {
    let image = oracle_cache
        .get_image_uncached(font_system, key)
        .expect("Inter glyph should rasterize");
    let distance = glyph_sdf_for_test(
        image.content,
        &image.data,
        image.placement.width,
        image.placement.height,
        spread,
    )
    .expect("Inter glyph should have a valid silhouette");
    let details = atlas
        .get_or_insert(device, queue, font_system, upload_cache, key, spread)
        .expect("effect glyph should fit")
        .expect("effect glyph should be non-empty");
    assert_eq!(
        distance.len(),
        (details.padded_size[0] * details.padded_size[1]) as usize
    );
    entries.push(ExpectedAtlasEntry {
        atlas_position: details.atlas_position,
        size: details.padded_size,
        distance,
        inserted_generation: atlas.stats().texture_generation,
    });
}

async fn metal_device() -> (wgpu::Device, wgpu::Queue, AdapterInfo) {
    let mut descriptor = InstanceDescriptor::new_without_display_handle();
    descriptor.backends = Backends::METAL;
    let instance = Instance::new(descriptor);
    let adapter = instance
        .request_adapter(&RequestAdapterOptions::default())
        .await
        .expect("the ignored Metal corpus requires a native Metal adapter");
    let info = adapter.get_info();
    assert_eq!(info.backend, wgpu::Backend::Metal);
    let (device, queue) = adapter
        .request_device(&DeviceDescriptor::default())
        .await
        .expect("Metal device creation should succeed");
    (device, queue, info)
}

fn deterministic_font_system() -> FontSystem {
    let mut database = fontdb::Database::new();
    database.load_font_data(INTER_BOLD.to_vec());
    assert_eq!(database.faces().count(), 1);
    database.set_sans_serif_family("Inter");
    FontSystem::new_with_locale_and_db("en-US".to_owned(), database)
}

fn glyph_key(font_system: &mut FontSystem, text: &str, font_size: f32) -> CacheKey {
    let mut buffer = TextBuffer::new(font_system, Metrics::new(font_size, font_size * 1.25));
    buffer.set_size(Some(256.0), Some(128.0));
    buffer.set_text(
        text,
        &Attrs::new().family(Family::SansSerif).weight(Weight::BOLD),
        Shaping::Advanced,
        None,
    );
    buffer.shape_until_scroll(font_system, false);
    let run = buffer.layout_runs().next().expect("one shaped Inter run");
    assert_eq!(run.glyphs.len(), 1);
    run.glyphs[0].physical((0.125, 0.375), 1.0).cache_key
}

fn read_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
    bytes_per_pixel: u32,
) -> (Vec<u8>, u32) {
    let unpadded = width * bytes_per_pixel;
    let bytes_per_row =
        unpadded.div_ceil(COPY_BYTES_PER_ROW_ALIGNMENT) * COPY_BYTES_PER_ROW_ALIGNMENT;
    let readback = device.create_buffer(&BufferDescriptor {
        label: Some("cryoglyph effect Metal readback"),
        size: u64::from(bytes_per_row) * u64::from(height),
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("cryoglyph effect Metal readback encoder"),
    });
    encoder.copy_texture_to_buffer(
        TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: Origin3d::ZERO,
            aspect: TextureAspect::All,
        },
        TexelCopyBufferInfo {
            buffer: &readback,
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);

    let (sender, receiver) = mpsc::channel();
    readback
        .slice(..)
        .map_async(MapMode::Read, move |result| sender.send(result).unwrap());
    device
        .poll(PollType::wait_indefinitely())
        .expect("Metal queue should complete");
    receiver
        .recv()
        .expect("map callback should run")
        .expect("readback should map");
    let bytes = readback.slice(..).get_mapped_range().to_vec();
    readback.unmap();
    (bytes, bytes_per_row)
}

fn artifact_directory() -> PathBuf {
    let target = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target"));
    target.join("cryoglyph-effect-gpu").join("metal")
}

fn write_manifest(adapter: &AdapterInfo, body: &str) {
    let directory = artifact_directory();
    std::fs::create_dir_all(&directory).expect("create Metal corpus artifact directory");
    let manifest = format!(
        "crate=cryoglyph {}\nwgpu=29\nadapter={}\nbackend={:?}\nvendor={}\ndevice={}\ndevice_type={:?}\ndriver={}\ndriver_info={}\n{}",
        env!("CARGO_PKG_VERSION"),
        adapter.name,
        adapter.backend,
        adapter.vendor,
        adapter.device,
        adapter.device_type,
        adapter.driver,
        adapter.driver_info,
        body,
    );
    std::fs::write(directory.join("manifest.txt"), manifest).expect("write Metal corpus manifest");
}
