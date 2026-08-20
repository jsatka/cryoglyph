const MAX_EFFECT_GLYPHS: u32 = 8u;
const FAR_DISTANCE: f32 = 1.0e6;

struct VertexInput {
    @builtin(vertex_index) vertex_index: u32,
    @location(0) position: vec2<i32>,
    @location(1) size: vec2<u32>,
    @location(2) glyph_range: vec2<u32>,
    @location(3) outline_color: vec4<f32>,
    @location(4) shadow_color: vec4<f32>,
    @location(5) options: vec4<f32>,
    @location(6) depth: f32,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) glyph_range: vec2<u32>,
    @location(1) @interpolate(flat) outline_color: vec4<f32>,
    @location(2) @interpolate(flat) shadow_color: vec4<f32>,
    @location(3) @interpolate(flat) options: vec4<f32>,
};

struct EffectGlyph {
    screen_position: vec2<i32>,
    atlas_position: vec2<u32>,
    size: vec2<u32>,
    clip_min: vec2<i32>,
    clip_max: vec2<i32>,
    span_alpha: f32,
    _pad: u32,
};

struct Params {
    screen_resolution: vec2<u32>,
    _pad: vec2<u32>,
};

struct DistanceSample {
    distance: f32,
    alpha: f32,
};

@group(0) @binding(0)
var effect_atlas: texture_2d<f32>;

@group(1) @binding(0)
var<storage, read> glyphs: array<EffectGlyph>;

@group(1) @binding(1)
var<uniform> params: Params;

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    let corner = vec2<u32>(input.vertex_index & 1u, (input.vertex_index >> 1u) & 1u);
    let pixel = input.position + vec2<i32>(input.size * corner);
    var output: VertexOutput;
    output.position = vec4<f32>(
        2.0 * vec2<f32>(pixel) / vec2<f32>(params.screen_resolution) - 1.0,
        input.depth,
        1.0,
    );
    output.position.y *= -1.0;
    output.glyph_range = input.glyph_range;
    output.outline_color = input.outline_color;
    output.shadow_color = input.shadow_color;
    output.options = input.options;
    return output;
}

fn fetch_glyph_distance(glyph: EffectGlyph, texel: vec2<i32>) -> f32 {
    // Every fetch is checked against the glyph-local padded rectangle before
    // atlas coordinates are formed. This prevents bilinear taps from reading
    // a neighboring allocation.
    if any(texel < vec2<i32>(0)) || any(texel >= vec2<i32>(glyph.size)) {
        return FAR_DISTANCE;
    }
    return textureLoad(effect_atlas, vec2<i32>(glyph.atlas_position) + texel, 0).r;
}

fn sample_glyph_distance(
    glyph: EffectGlyph,
    sample_position: vec2<f32>,
    output_position: vec2<f32>,
) -> f32 {
    if any(output_position < vec2<f32>(glyph.clip_min))
        || any(output_position >= vec2<f32>(glyph.clip_max)) {
        return FAR_DISTANCE;
    }
    let texture_position = sample_position - vec2<f32>(glyph.screen_position);
    let centered = texture_position - vec2<f32>(0.5);
    let base = vec2<i32>(floor(centered));
    let fraction = fract(centered);
    let top = mix(
        fetch_glyph_distance(glyph, base),
        fetch_glyph_distance(glyph, base + vec2<i32>(1, 0)),
        fraction.x,
    );
    let bottom = mix(
        fetch_glyph_distance(glyph, base + vec2<i32>(0, 1)),
        fetch_glyph_distance(glyph, base + vec2<i32>(1, 1)),
        fraction.x,
    );
    return mix(top, bottom, fraction.y);
}

fn sample_group(
    sample_position: vec2<f32>,
    output_position: vec2<f32>,
    glyph_range: vec2<u32>,
) -> DistanceSample {
    var result = DistanceSample(FAR_DISTANCE, 0.0);
    for (var local_index = 0u; local_index < MAX_EFFECT_GLYPHS; local_index += 1u) {
        if local_index >= glyph_range.y {
            break;
        }
        let glyph = glyphs[glyph_range.x + local_index];
        let distance = sample_glyph_distance(glyph, sample_position, output_position);
        if distance < result.distance {
            result.distance = distance;
            result.alpha = glyph.span_alpha;
        }
    }
    return result;
}

fn over(under: vec4<f32>, color: vec4<f32>, coverage: f32) -> vec4<f32> {
    let safe_color = clamp(color, vec4<f32>(0.0), vec4<f32>(1.0));
    let alpha = clamp(safe_color.a * coverage, 0.0, 1.0);
    return vec4<f32>(
        safe_color.rgb * alpha + under.rgb * (1.0 - alpha),
        alpha + under.a * (1.0 - alpha),
    );
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let original = sample_group(input.position.xy, input.position.xy, input.glyph_range);
    let outline_coverage = original.alpha * (1.0 - smoothstep(
        input.options.x - 0.5,
        input.options.x + 0.5,
        original.distance,
    ));

    let shadow_position = input.position.xy - input.options.yz;
    let shadow = sample_group(shadow_position, input.position.xy, input.glyph_range);
    let shadow_feather = max(input.options.w, 0.5);
    let shadow_coverage = shadow.alpha * (1.0 - smoothstep(
        -shadow_feather,
        shadow_feather,
        shadow.distance,
    ));

    var result = over(vec4<f32>(0.0), input.shadow_color, shadow_coverage);
    result = over(result, input.outline_color, outline_coverage);
    return result;
}
