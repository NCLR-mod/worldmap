//! World Map for Horizon: a self-writing full-screen map.
//!
//! Opens with `M`. The panel always shows one 1024x1024 image of the world around the player: the
//! image is a 4x4 grid of 256x256 tiles composed from the chunks the client holds, at one of four
//! detail levels (2, 1, 1/2 or 1/4 pixels per block), so the panel spans 512 to 4096 blocks. Each
//! column is coloured by vanilla's own map colour for the block it ends in and shaded the way
//! `MapItem.update` shades it: a slope against the column to the left, the same +-0.6 thresholds,
//! the same 180/220/255 modifiers and the same half-pixel dither.
//!
//! Waypoints work as the original's: created on the panel (`N`), removed at the cursor (`X`), drawn
//! on the map and as beams in the world (`submit_custom_geometry`), and remembered per world and
//! dimension in the mod's own data folder. A death adds one where the player died.
//!
//! Cave mode (`V`) draws the floor under the player instead of the surface, in a smaller radius
//! because the client can only read one block at a time. The `fair_play` setting turns cave mode,
//! the world beams and the cursor coordinates off, so the map shows only what vanilla would.
//!
//! Panning and zooming never resend the image: the drawn tiles slide under the panel, and the image
//! is recomposed only for the tiles whose chunks changed, when the detail level changes, or when
//! the player walks out of the anchored grid.

use mod_api::{
    ClientHost, ClientTickPreEvent, ConfigPath, Flow, Heightmap, Hooks, HostBlockStates,
    KeyRegistration, LevelRef, Registrar, RegistrationContext, ScreenKeyPressedPreEvent,
    ScreenMouseDraggedPreEvent, ScreenMouseScrolledPreEvent, ScreenRenderPostEvent,
    SettingSpec, SubmitCustomGeometryEvent, WorldDepth, WorldLine,
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

/// This mod's id: what its key mappings, its screen and its settings are registered under.
const MOD: &str = "worldmap";
/// The mapping that opens the map (`M`, as the original).
const KEY_MAP: &str = "map";
/// The image's side in texels; `MOD_IMAGE_SIZE` in the client is 1024.
const IMG: usize = 1024;
/// One tile of the 4x4 image grid, in texels.
const TILE: usize = IMG / 4;
/// The sprite `mod_image` publishes.
const SPRITE: &str = "horizon/modimage";
/// What an unscanned column draws as.
const UNEXPLORED: [u8; 4] = [14, 14, 18, 255];
/// Blocks per texel at each detail level: 1, 2, 4, so the panel spans 1024, 2048 or 4096 blocks.
const LEVEL_BLOCKS: [u32; 3] = [1, 2, 4];
/// From this level on the map is coarser than one texel a block, and labels stay readable.
const LEVEL_FIRST: usize = 0;
/// The level the map opens at: one pixel per block, 1024 blocks across.
const DEFAULT_LEVEL: usize = 0;
/// Chunks per side in one saved region file.
const REGION: i32 = 16;
/// Chunks scanned around the player for the surface.
const SCAN_RADIUS: i32 = 8;
/// Chunks scanned around the player in cave mode (a block read a column is slow).
const CAVE_RADIUS: i32 = 8;
/// Cave scans run every other tick: one chunk is up to a few thousand block reads.
const CAVE_EVERY: u64 = 2;
/// The cave manifest is written at most this often (it lists every sampled chunk).
const MANIFEST_MS: u64 = 15_000;
/// The most chunk entries one manifest writes; past it the manifest is totals and a sample.
const MANIFEST_CHUNKS: usize = 20_000;
/// The most unexplored coordinates one manifest lists.
const MANIFEST_UNEXPLORED: usize = 512;
/// How far under the player's feet cave mode looks for a floor.
const CAVE_DEPTH: i32 = 48;
/// A tile older than this is scanned again (blocks change).
const RESCAN_MS: u64 = 30_000;
/// The image is recomposed at most this often while it keeps changing.
const COMPOSE_MS: u64 = 350;
/// Dirty regions are written at most this often.
const SAVE_MS: u64 = 5_000;
/// How far a waypoint's beam reaches above its block.
const BEAM_HEIGHT: f64 = 24.0;
/// Waypoints further than this from the player draw no beam.
const BEAM_RANGE: f64 = 256.0;
/// The colours a waypoint cycles through (`0xAARRGGBB`).
const WAYPOINT_COLOURS: [u32; 8] = [
    0xFF_FF_55_55, 0xFF_55_AA_FF, 0xFF_55_DD_66, 0xFF_FF_CC_44, 0xFF_CC_66_FF, 0xFF_44_DD_DD,
    0xFF_FF_88_CC, 0xFF_DD_DD_DD,
];

// ---------------------------------------------------------------------------
// Vanilla's map colours
// ---------------------------------------------------------------------------

/// `MapColor.col` by id (`MapColor.getColorFromPackedId`), copied from the client's own table
/// (`crates/horizon-items/src/blocks.rs`, `MAP_COLORS`), so a column looks as it does on a map.
const MAP_COLORS: [u32; 62] = [
    0, 8368696, 16247203, 13092807, 16711680, 10526975, 10987431, 31744, 16777215, 10791096,
    9923917, 7368816, 4210943, 9402184, 16776437, 14188339, 11685080, 6724056, 15066419, 8375321,
    15892389, 5000268, 10066329, 5013401, 8339378, 3361970, 6704179, 6717235, 10040115, 1644825,
    16445005, 6085589, 4882687, 55610, 8476209, 7340544, 13742497, 10441252, 9787244, 7367818,
    12223780, 6780213, 10505550, 3746083, 8874850, 5725276, 8014168, 4996700, 4993571, 5001770,
    9321518, 2430480, 12398641, 9715553, 6035741, 1474182, 3837580, 5647422, 1356933, 6579300,
    14200723, 8365974,
];

/// The four brightness modifiers, by the packed low two bits.
const SHADE: [u32; 4] = [180, 220, 255, 135];

/// Water's map colour: it shades by depth, which this map keeps no data for.
const WATER: u8 = 12;

/// RGBA for each of the 256 packed column values.
fn palette() -> &'static [[u8; 4]; 256] {
    static PALETTE: OnceLock<[[u8; 4]; 256]> = OnceLock::new();
    PALETTE.get_or_init(|| {
        let mut table = [[0u8; 4]; 256];
        for (packed, entry) in table.iter_mut().enumerate() {
            let packed = packed as u8;
            let id = usize::from(packed >> 2);
            if id == 0 || id >= MAP_COLORS.len() {
                continue;
            }
            let modifier = SHADE[usize::from(packed & 3)];
            let colour = MAP_COLORS[id];
            let channel = |shift: u32| ((colour >> shift & 255) * modifier / 255) as u8;
            *entry = [channel(16), channel(8), channel(0), 255];
        }
        table
    })
}

// ---------------------------------------------------------------------------
// Data
// ---------------------------------------------------------------------------

/// One chunk's worth of columns: a packed map colour per block position, surface and cave.
#[derive(Clone)]
struct Tile {
    /// `id << 2 | shade`, 0 for a column with no colour.
    surface: [u8; 256],
    /// The same for the floor under the player, once cave mode looked at this chunk.
    cave: Option<Box<[u8; 256]>>,
}

impl Default for Tile {
    fn default() -> Self {
        Self {
            surface: [0u8; 256],
            cave: None,
        }
    }
}

impl Tile {
    /// The column at chunk-local `x`, `z`, surface or cave floor.
    fn get(&self, x: i32, z: i32, cave: bool) -> u8 {
        let at = (z * 16 + x) as usize;
        match (cave, &self.cave) {
            (true, Some(floor)) => floor[at],
            (true, None) => 0,
            (false, _) => self.surface[at],
        }
    }
}

/// Everything the map knows about one world and dimension.
#[derive(Default)]
struct Dimension {
    /// The level id (`minecraft:overworld`).
    name: String,
    /// The world the map belongs to: a world's folder, or a server's address.
    world: String,
    tiles: BTreeMap<(i32, i32), Tile>,
    /// When each chunk was scanned, for the rescan clock (`millis`), surface and cave.
    scanned: BTreeMap<(i32, i32), u64>,
    cave_scanned: BTreeMap<(i32, i32), u64>,
    /// Regions whose file was read (or found missing).
    regions: BTreeSet<(i32, i32)>,
    /// Regions changed since the last save.
    dirty: BTreeSet<(i32, i32)>,
}

/// A place the player marked.
#[derive(Clone)]
struct Waypoint {
    name: String,
    x: i32,
    y: i32,
    z: i32,
    colour: u32,
}

/// The view: where the panel looks, how far in, and whether it follows the player.
struct View {
    centre_x: f64,
    centre_z: f64,
    level: usize,
    follow: bool,
    cave: bool,
}

impl Default for View {
    fn default() -> Self {
        Self {
            centre_x: 0.0,
            centre_z: 0.0,
            level: DEFAULT_LEVEL,
            follow: true,
            cave: false,
        }
    }
}

/// The composed image and what it was composed for.
#[derive(Default)]
struct Image {
    rgba: Vec<u8>,
    /// The image's top-left block for the grid the pixels show.
    origin: (i32, i32),
    /// Tiles whose pixels no longer match their chunks.
    dirty: [bool; 16],
    /// Whether the pixels were composed at all (the atlas copy may still be blank).
    composed: bool,
    composed_at: u64,
}

#[derive(Default)]
struct State {
    dimension: Option<Dimension>,
    view: View,
    image: Image,
    /// Chunks still to scan, nearest first.
    queue: Vec<(i32, i32)>,
    /// When the queue was last refilled.
    refilled_at: u64,
    saved_at: u64,
    /// Client ticks seen, so cave scans can run on every other one.
    tick: u64,
    /// Cave data changed since the manifest was written.
    cave_dirty: bool,
    cave_saved_at: u64,
    waypoints: Vec<Waypoint>,
    /// The local player's last health, for the death marker.
    health: Option<f32>,
    /// Set while a death marker was added, cleared when the player is alive again.
    died: bool,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Set by `M` on the key hook, which has no mutable host: the next tick closes the screen.
static CLOSE_REQUIRED: AtomicBool = AtomicBool::new(false);

fn with_state<T>(f: impl FnOnce(&mut State) -> T) -> T {
    let mut guard = STATE.lock().unwrap();
    let state = guard.get_or_insert_with(State::default);
    f(state)
}

// ---------------------------------------------------------------------------
// Geometry, shared by the drawing and the input
// ---------------------------------------------------------------------------

/// The panel's square: side and top-left, from the GUI size the draw is told.
fn panel(width: f32, height: f32) -> (f32, f32, f32) {
    let side = (height - 44.0).min(width - 24.0).max(64.0);
    let left = ((width - side) / 2.0).floor();
    let top = ((height - side) / 2.0).floor();
    (left, top, side)
}

/// The blocks the panel spans at `level`.
fn span_blocks(level: usize) -> i32 {
    IMG as i32 * LEVEL_BLOCKS[level.min(LEVEL_BLOCKS.len() - 1)] as i32
}

/// The image's top-left block for the grid a view at `level` uses: snapped to a 64-block grid of
/// the level's own scale, so the player stays near the middle without a recomposition each step.
fn image_origin(centre: f64, level: usize) -> i32 {
    let span = f64::from(span_blocks(level));
    // An eighth of the span: the player stays inside the middle quarter, and walking recomposes
    // once every 128, 256 or 512 blocks rather than every step.
    let snap = span / 8.0;
    (((centre - span / 2.0) / snap).round() * snap) as i32
}

/// Where the panel puts block `(x, z)` for the current view: the GUI position of its top-left.
fn block_to_panel(view: &View, _image: &Image, panel_left: f32, panel_top: f32, side: f32, x: f64, z: f64) -> (f32, f32) {
    let level = view.level.min(LEVEL_BLOCKS.len() - 1);
    let span = f64::from(span_blocks(level));
    let per_block = f64::from(side) / span;
    // The panel's middle is the view's centre; the image slides under it by the same amount.
    (
        panel_left + side / 2.0 + ((x - view.centre_x) * per_block) as f32,
        panel_top + side / 2.0 + ((z - view.centre_z) * per_block) as f32,
    )
}

/// The block a GUI position points at, by the inverse of `block_to_panel`.
fn panel_to_block(view: &View, _image: &Image, panel_left: f32, panel_top: f32, side: f32, cursor: [f32; 2]) -> (i32, i32) {
    let level = view.level.min(LEVEL_BLOCKS.len() - 1);
    let span = f64::from(span_blocks(level));
    let per_block = f64::from(side) / span;
    let x = view.centre_x + f64::from(cursor[0] - panel_left - side / 2.0) / per_block;
    let z = view.centre_z + f64::from(cursor[1] - panel_top - side / 2.0) / per_block;
    (x.floor() as i32, z.floor() as i32)
}

// ---------------------------------------------------------------------------
// Paths
// ---------------------------------------------------------------------------

/// A name fit for a path component: `:` and `/` are not file names on every platform.
fn sanitize(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        out.push(match ch {
            ':' | '/' | '\\' | ' ' | '?' | '*' | '"' | '<' | '>' | '|' => '_',
            other => other,
        });
    }
    out
}

/// The saved file for one region of one dimension.
fn region_path(dimension: &Dimension, region: (i32, i32)) -> Option<ConfigPath> {
    ConfigPath::new(&format!(
        "maps/{}/r.{}.{}.bin",
        sanitize(&format!("{}@{}", dimension.name, dimension.world)),
        region.0,
        region.1
    ))
    .ok()
}

/// The cave manifest for one dimension: which chunks were sampled for the cave floor, which of
/// them found one, and where the window still has holes.
fn manifest_path(dimension: &Dimension) -> Option<ConfigPath> {
    ConfigPath::new(&format!(
        "cave/{}.json",
        sanitize(&format!("{}@{}", dimension.name, dimension.world))
    ))
    .ok()
}

/// A JSON string body, with the two characters that would end it escaped.
fn json_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            other => out.push(other),
        }
    }
    out
}

/// The cave manifest as JSON: the explored chunks with their floor flag, the unexplored holes in
/// the window those chunks cover, and the totals. Hand-written, so no serializer is linked in.
fn cave_manifest(dimension: &Dimension, radius: i32) -> String {
    let mut sampled = Vec::new();
    let mut with_floor = 0usize;
    let (mut min_x, mut min_z, mut max_x, mut max_z) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
    for (&(cx, cz), tile) in &dimension.tiles {
        let Some(floor) = &tile.cave else {
            continue;
        };
        let found = floor.iter().any(|value| *value != 0);
        if found {
            with_floor += 1;
        }
        min_x = min_x.min(cx);
        min_z = min_z.min(cz);
        max_x = max_x.max(cx);
        max_z = max_z.max(cz);
        sampled.push(((cx, cz), found));
    }
    // The window is every chunk within `radius` of a sampled one; what is not sampled is a hole.
    // Walking the whole window is quadratic in the explored area, so a big map estimates it.
    let mut holes = Vec::new();
    let mut estimated = false;
    if !sampled.is_empty() && sampled.len() > 4096 {
        estimated = true;
    } else if !sampled.is_empty() {
        let known: BTreeSet<(i32, i32)> = sampled.iter().map(|(chunk, _)| *chunk).collect();
        let mut seen = BTreeSet::new();
        for ((cx, cz), _) in &sampled {
            for dz in -radius..=radius {
                for dx in -radius..=radius {
                    let chunk = (cx + dx, cz + dz);
                    if !known.contains(&chunk) && seen.insert(chunk) {
                        holes.push(chunk);
                    }
                }
            }
        }
    }
    let mut out = String::with_capacity(96 + sampled.len() * 32);
    out.push_str("{\n");
    out.push_str("  \"version\": 1,\n");
    out.push_str(&format!("  \"dimension\": \"{}\",\n", json_escape(&dimension.name)));
    out.push_str(&format!("  \"world\": \"{}\",\n", json_escape(&dimension.world)));
    out.push_str(&format!("  \"radius_chunks\": {radius},\n"));
    out.push_str(&format!("  \"depth_blocks\": {CAVE_DEPTH},\n"));
    out.push_str(&format!(
        "  \"totals\": {{\"sampled\": {}, \"with_floor\": {}, \"empty\": {}, \"blocks\": {}, \"unexplored_in_window\": {}}},\n",
        sampled.len(),
        with_floor,
        sampled.len() - with_floor,
        sampled.len() * 256,
        holes.len()
    ));
    if estimated {
        let wide = i64::from(max_x - min_x + 1 + 2 * radius);
        let tall = i64::from(max_z - min_z + 1 + 2 * radius);
        let window = (wide * tall).max(0) as usize;
        out.push_str(&format!(
            "  \"unexplored_estimated\": true,\n  \"window_chunks\": {window},\n"
        ));
    }
    if sampled.is_empty() {
        out.push_str("  \"bounds\": null,\n");
    } else {
        out.push_str(&format!(
            "  \"bounds\": [[{min_x}, {min_z}], [{max_x}, {max_z}]],\n"
        ));
    }
    let listed = sampled.len().min(MANIFEST_CHUNKS);
    out.push_str(&format!(
        "  \"truncated\": {},\n",
        sampled.len() > MANIFEST_CHUNKS
    ));
    out.push_str("  \"explored\": [");
    for (index, ((cx, cz), found)) in sampled.iter().take(listed).enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"x\":{cx},\"z\":{cz},\"floor\":{found}}}"
        ));
    }
    out.push_str("],\n");
    out.push_str("  \"unexplored\": [");
    for (index, (cx, cz)) in holes.iter().take(MANIFEST_UNEXPLORED).enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str(&format!("[{cx},{cz}]"));
    }
    out.push_str("]\n}\n");
    out
}

/// Writes the cave manifest of `dimension`.
fn save_manifest(host: &dyn ClientHost, dimension: &Dimension) {
    let Some(path) = manifest_path(dimension) else {
        return;
    };
    let text = cave_manifest(dimension, CAVE_RADIUS);
    let _ = host.data_files().write(&path, text.as_bytes());
}

/// The waypoints file for one dimension.
fn waypoints_path(dimension: &Dimension) -> Option<ConfigPath> {
    ConfigPath::new(&format!(
        "waypoints/{}.txt",
        sanitize(&format!("{}@{}", dimension.name, dimension.world))
    ))
    .ok()
}

fn region_of(chunk: (i32, i32)) -> (i32, i32) {
    (chunk.0.div_euclid(REGION), chunk.1.div_euclid(REGION))
}

// ---------------------------------------------------------------------------
// Region files
// ---------------------------------------------------------------------------

/// The file's magic: present in files written by 0.2 and later.
const MAGIC: &[u8; 4] = b"WMP2";

/// Reads one region file into `dimension`, if it was not read before.
///
/// A 0.1 file starts with a chunk count; a 0.2 file starts with `WMP2` and a version byte, and its
/// records carry the cave layer too.
fn load_region(host: &dyn ClientHost, dimension: &mut Dimension, region: (i32, i32)) {
    if !dimension.regions.insert(region) {
        return;
    }
    let Some(path) = region_path(dimension, region) else {
        return;
    };
    let Ok(bytes) = host.data_files().read(&path) else {
        return;
    };
    let word = |at: usize| -> Option<u32> {
        bytes
            .get(at..at + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    let (mut at, count, v2) = if bytes.starts_with(MAGIC) {
        match word(5) {
            Some(count) => (9usize, count, true),
            None => return,
        }
    } else {
        match word(0) {
            Some(count) => (4usize, count, false),
            None => return,
        }
    };
    for _ in 0..count {
        let (Some(cx), Some(cz)) = (word(at), word(at + 4)) else {
            return;
        };
        at += 8;
        let (Some(surface), Some(flags)) = (
            bytes.get(at..at + 256).map(<[u8]>::to_vec),
            bytes.get(at + 256).copied(),
        ) else {
            return;
        };
        at += 257;
        let mut tile = Tile::default();
        tile.surface.copy_from_slice(&surface);
        if v2 && flags & 1 != 0 {
            match bytes.get(at..at + 256) {
                Some(cave) => {
                    let mut floor = Box::new([0u8; 256]);
                    floor.copy_from_slice(cave);
                    tile.cave = Some(floor);
                    at += 256;
                }
                None => return,
            }
        }
        dimension
            .tiles
            .entry((cx as i32, cz as i32))
            .or_insert(tile);
    }
}

/// Writes every dirty region of `dimension`.
fn save(host: &dyn ClientHost, dimension: &mut Dimension) {
    let regions: Vec<(i32, i32)> = dimension.dirty.iter().copied().collect();
    for region in regions {
        let Some(path) = region_path(dimension, region) else {
            continue;
        };
        let (rx, rz) = region;
        let chunks: Vec<((i32, i32), &Tile)> = dimension
            .tiles
            .iter()
            .filter(|((cx, cz), _)| cx.div_euclid(REGION) == rx && cz.div_euclid(REGION) == rz)
            .map(|(key, tile)| (*key, tile))
            .collect();
        let mut bytes = Vec::with_capacity(9 + chunks.len() * 521);
        bytes.extend_from_slice(MAGIC);
        bytes.push(2);
        bytes.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
        for ((cx, cz), tile) in &chunks {
            bytes.extend_from_slice(&cx.to_le_bytes());
            bytes.extend_from_slice(&cz.to_le_bytes());
            bytes.extend_from_slice(&tile.surface[..]);
            match &tile.cave {
                Some(floor) => {
                    bytes.push(1);
                    bytes.extend_from_slice(&floor[..]);
                }
                None => bytes.push(0),
            }
        }
        let _ = host.data_files().write(&path, &bytes);
        dimension.dirty.remove(&region);
    }
}

// ---------------------------------------------------------------------------
// Waypoints
// ---------------------------------------------------------------------------

/// Reads the waypoints of `dimension`.
fn load_waypoints(host: &dyn ClientHost, dimension: &Dimension) -> Vec<Waypoint> {
    let Some(path) = waypoints_path(dimension) else {
        return Vec::new();
    };
    let Ok(bytes) = host.data_files().read(&path) else {
        return Vec::new();
    };
    let Ok(text) = String::from_utf8(bytes) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in text.lines() {
        let mut parts = line.split('\t');
        let (Some(name), Some(x), Some(y), Some(z), Some(colour)) = (
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
        ) else {
            continue;
        };
        let (Ok(x), Ok(y), Ok(z)) = (x.parse(), y.parse(), z.parse()) else {
            continue;
        };
        let colour = u32::from_str_radix(colour.trim_start_matches("0x"), 16)
            .unwrap_or(WAYPOINT_COLOURS[0]);
        out.push(Waypoint {
            name: name.to_owned(),
            x,
            y,
            z,
            colour,
        });
    }
    out
}

/// Writes the waypoint list of `dimension`.
fn save_waypoints(host: &dyn ClientHost, dimension: &Dimension, waypoints: &[Waypoint]) {
    let Some(path) = waypoints_path(dimension) else {
        return;
    };
    let mut text = String::new();
    for point in waypoints {
        text.push_str(&format!(
            "{}\t{}\t{}\t{}\t0x{:08X}\n",
            point.name, point.x, point.y, point.z, point.colour
        ));
    }
    let _ = host.data_files().write(&path, text.as_bytes());
}

/// The squared distance between a waypoint and a block, in blocks.
fn distance(point: &Waypoint, x: f64, z: f64) -> f64 {
    let dx = f64::from(point.x) - x;
    let dz = f64::from(point.z) - z;
    dx * dx + dz * dz
}

// ---------------------------------------------------------------------------
// Scanning
// ---------------------------------------------------------------------------

/// The map colour of the column `(x, z)` at height `y` and downwards a few blocks.
fn column_colour(host: &dyn ClientHost, level: LevelRef, x: i32, z: i32, top: i32) -> u8 {
    let mut y = top;
    for step in 0..4 {
        if let Some(state) = level.block_state(host, [x, y, z])
            && let Some(id) = host.block_states().map_color(state)
            && id != 0
        {
            return id;
        }
        if step == 3 {
            break;
        }
        y -= 1;
    }
    0
}

/// Vanilla's shade for one column: a slope against the column before it, dithered.
fn shade(colour: u8, height: i32, previous: Option<i32>, parity: f64) -> u8 {
    if colour == WATER {
        // Water's own rule is `depth * 0.1 + parity * 0.2`; depth is not kept here.
        return if parity * 0.2 > 0.5 { 2 } else { 1 };
    }
    let diff = match previous {
        Some(was) => f64::from(height - was) + (parity - 0.5) * 0.4,
        None => (parity - 0.5) * 0.4,
    };
    if diff > 0.6 {
        2
    } else if diff < -0.6 {
        0
    } else {
        1
    }
}

/// Scans one chunk: its surface, or the cave floor under `feet`.
fn scan_chunk(
    host: &dyn ClientHost,
    _level: LevelRef,
    chunk: (i32, i32),
    cave: bool,
    feet: i32,
) -> Option<[u8; 256]> {
    let base_x = chunk.0 * 16;
    let base_z = chunk.1 * 16;
    let mut columns = Vec::with_capacity(256);
    for z in 0..16 {
        for x in 0..16 {
            columns.push((base_x + x, base_z + z));
        }
    }
    // One read for the whole chunk: 0020's `client_read_columns` returns every column's blocks at
    // once, so a tile costs four calls (one per 8x8 chunk block) instead of 65,536 block reads.
    // The surface needs the four blocks under each height; cave mode the 48 under the player.
    let (below, above) = if cave {
        (CAVE_DEPTH as u32, 1u32)
    } else {
        (3u32, 1u32)
    };
    let read = host
        .client_read_columns(&columns, Heightmap::WorldSurface, (below, above))
        .ok()?;
    let span = (below + above) as usize;
    if read.bases.len() != 256 || read.blocks.len() != 256 * span {
        return None;
    }
    // The palette's map colours, resolved once per chunk.
    let states = host.block_states();
    let colours: Vec<u8> = read
        .palette
        .iter()
        .map(|state| states.map_color(*state).unwrap_or(0))
        .collect();

    let mut packed = [0u8; 256];
    let mut previous: Option<i32> = None;
    for index in 0..256 {
        let Some(base) = read.bases[index] else {
            // A column this client does not hold breaks the run, as a chunk edge does.
            previous = None;
            continue;
        };
        let lowest = base - below as i32;
        let row = &read.blocks[index * span..(index + 1) * span];
        if cave {
            // The topmost colour at or under the player's feet, inside the read window.
            let from = (feet - 1).clamp(lowest, base - 1) - lowest;
            let mut found = None;
            for at in (0..=from as usize).rev() {
                let colour = colours.get(usize::from(row[at])).copied().unwrap_or(0);
                if colour != 0 {
                    found = Some((lowest + at as i32, colour));
                    break;
                }
            }
            match found {
                Some((y, colour)) => {
                    packed[index] = colour << 2 | 1;
                    previous = Some(y);
                }
                None => previous = None,
            }
            continue;
        }
        // The surface: the four blocks under the height, top first.
        let mut colour = 0u8;
        for at in (span - 4..span).rev() {
            let value = colours.get(usize::from(row[at])).copied().unwrap_or(0);
            if value != 0 {
                colour = value;
                break;
            }
        }
        let parity = f64::from(((index % 16) ^ (index / 16)) as i32 & 1);
        if colour != 0 {
            packed[index] = colour << 2 | shade(colour, base, previous, parity);
        }
        previous = Some(base);
    }
    Some(packed)
}

/// Keeps the dimension in step with the world and level in place.
fn enter_dimension(host: &mut dyn ClientHost, state: &mut State) {
    let name = host.dimension().to_owned();
    let world = world_key(host);
    let same = state
        .dimension
        .as_ref()
        .is_some_and(|d| d.name == name && d.world == world);
    if same {
        return;
    }
    if let Some(mut old) = state.dimension.take() {
        save(&*host, &mut old);
        save_manifest(&*host, &old);
        state.cave_dirty = false;
    }
    let dimension = Dimension {
        name,
        world,
        ..Dimension::default()
    };
    state.waypoints = load_waypoints(&*host, &dimension);
    state.dimension = Some(dimension);
    state.queue.clear();
    mark_all(&mut state.image);
}

/// A stable name for the world the map belongs to: a world's folder, or a server's address.
fn world_key(host: &dyn ClientHost) -> String {
    match host.client_session().client_server() {
        Some(server) => {
            if let Some(folder) = server.save_folder.clone() {
                return format!("singleplayer_{folder}");
            }
            if let Some(address) = server.address.clone() {
                return sanitize(&address);
            }
            match server.name.clone() {
                Some(name) => sanitize(&name),
                None => "unknown".to_owned(),
            }
        }
        None => "unknown".to_owned(),
    }
}

/// Marks every image tile for recomposition.
fn mark_all(image: &mut Image) {
    image.dirty = [true; 16];
}

/// Marks the image tiles a chunk belongs to, for the grid the image is anchored on.
fn mark_tiles_of(image: &mut Image, chunk: (i32, i32), level: usize) {
    let blocks = LEVEL_BLOCKS[level.min(LEVEL_BLOCKS.len() - 1)] as i32;
    // One image tile covers `TILE` texels, so `TILE * blocks` world blocks.
    let tile_blocks = TILE as i32 * blocks;
    let block_x = chunk.0 * 16;
    let block_z = chunk.1 * 16;
    let tx = (block_x - image.origin.0).div_euclid(tile_blocks);
    let ty = (block_z - image.origin.1).div_euclid(tile_blocks);
    if (0..4).contains(&tx) && (0..4).contains(&ty) {
        image.dirty[(ty * 4 + tx) as usize] = true;
    }
}

/// Refills the scan queue around `centre` and scans the chunk nearest the player.
fn scan(host: &mut dyn ClientHost, state: &mut State, centre: (i32, i32), feet: i32) {
    let now = host.millis();
    let cave = state.view.cave;
    if cave && state.tick % CAVE_EVERY != 0 {
        return;
    }
    let radius = if cave { CAVE_RADIUS } else { SCAN_RADIUS };
    if state.queue.is_empty()
        && now.saturating_sub(state.refilled_at) > 1000
        && let Some(dimension) = state.dimension.as_ref()
    {
        state.refilled_at = now;
        let mut queue = Vec::with_capacity(((radius * 2 + 1) * (radius * 2 + 1)) as usize);
        for dz in -radius..=radius {
            for dx in -radius..=radius {
                let chunk = (centre.0 + dx, centre.1 + dz);
                let entry = if cave {
                    dimension.cave_scanned.get(&chunk)
                } else {
                    dimension.scanned.get(&chunk)
                };
                if entry.is_none_or(|at| now.saturating_sub(*at) > RESCAN_MS) {
                    queue.push(chunk);
                }
            }
        }
        // Farthest first, so taking the nearest is a `pop`. `Vec::remove` inlines an assertion
        // whose std instantiation the shipped std does not carry, and the client then refuses the
        // whole module (worldmap was refused for exactly that).
        queue.sort_by_key(|(cx, cz)| -((cx - centre.0).pow(2) + (cz - centre.1).pow(2)));
        state.queue = queue;
    }
    let Some(chunk) = state.queue.pop() else {
        return;
    };
    let Some(level) = host.level(&state.dimension.as_ref().unwrap().name) else {
        return;
    };
    let region = region_of(chunk);
    if let Some(dimension) = state.dimension.as_mut() {
        load_region(&*host, dimension, region);
    }
    let scanned = scan_chunk(&*host, level, chunk, cave, feet);
    let view_level = state.view.level;
    let Some(dimension) = state.dimension.as_mut() else {
        return;
    };
    let Some(packed) = scanned else {
        // Not held yet: leave it unscanned so the next refill picks it up again.
        if cave {
            dimension.cave_scanned.remove(&chunk);
        } else {
            dimension.scanned.remove(&chunk);
        }
        return;
    };
    let tile = dimension.tiles.entry(chunk).or_default();
    let changed = if cave {
        match &tile.cave {
            Some(old) => **old != packed,
            None => true,
        }
    } else {
        tile.surface != packed
    };
    if cave {
        tile.cave = Some(Box::new(packed));
        dimension.cave_scanned.insert(chunk, now);
        state.cave_dirty = true;
    } else {
        tile.surface = packed;
        dimension.scanned.insert(chunk, now);
    }
    dimension.dirty.insert(region);
    if changed {
        mark_tiles_of(&mut state.image, chunk, view_level);
    }
}

// ---------------------------------------------------------------------------
// Composition
// ---------------------------------------------------------------------------

/// Composes the dirty image tiles and uploads the image when anything changed.
fn compose(host: &mut dyn ClientHost, state: &mut State) {
    let level = state.view.level.min(LEVEL_BLOCKS.len() - 1);
    let span = span_blocks(level);
    let blocks = LEVEL_BLOCKS[level] as i32;
    let origin_x = image_origin(state.view.centre_x, level);
    let origin_z = image_origin(state.view.centre_z, level);
    let mut reanchored = false;
    if (origin_x, origin_z) != state.image.origin {
        state.image.origin = (origin_x, origin_z);
        mark_all(&mut state.image);
        reanchored = true;
    }
    let any_dirty = state.image.dirty.iter().any(|dirty| *dirty);
    if !any_dirty && state.image.composed {
        return;
    }
    let now = host.millis();
    if !reanchored && now.saturating_sub(state.image.composed_at) < COMPOSE_MS {
        return;
    }
    // Every region the image touches has to be in memory first.
    let mut regions = Vec::new();
    for rz in (origin_z >> 4)..=((origin_z + span - 1) >> 4) {
        for rx in (origin_x >> 4)..=((origin_x + span - 1) >> 4) {
            regions.push((rx, rz));
        }
    }
    if let Some(dimension) = state.dimension.as_mut() {
        for region in regions {
            load_region(&*host, dimension, region);
        }
    }
    let Some(dimension) = state.dimension.as_ref() else {
        return;
    };
    if state.image.rgba.len() != IMG * IMG * 4 {
        state.image.rgba = vec![0u8; IMG * IMG * 4];
    }
    let table = palette();
    let cave = state.view.cave;
    let pixels = &mut state.image.rgba;
    let changed_tiles: Vec<usize> = (0..16).filter(|index| state.image.dirty[*index]).collect();
    let dirty = changed_tiles.clone();
    for index in dirty {
        let tx = (index % 4) as i32;
        let ty = (index / 4) as i32;
        // Where this image tile starts, in world blocks.
        let tile_blocks = TILE as i32 * blocks;
        let tile_x = origin_x + tx * tile_blocks;
        let tile_z = origin_z + ty * tile_blocks;
        for row in 0..TILE {
            let world_z = tile_z + row as i32 * blocks;
            let chunk_z = world_z >> 4;
            let local_z = world_z & 15;
            for col in 0..TILE {
                let world_x = tile_x + col as i32 * blocks;
                let chunk_x = world_x >> 4;
                let local_x = world_x & 15;
                let source = dimension
                    .tiles
                    .get(&(chunk_x, chunk_z))
                    .map_or(UNEXPLORED, |tile| {
                        table[usize::from(tile.get(local_x, local_z, cave))]
                    });
                let px = tx as usize * TILE + col;
                let py = ty as usize * TILE + row;
                let at = (py * IMG + px) * 4;
                pixels[at..at + 4].copy_from_slice(&source);
            }
        }
        state.image.dirty[index] = false;
    }
    // The first image is uploaded whole; after that only the tiles that changed, 256 KiB each
    // instead of 4 MiB (0021's `mod_image_patch`).
    let first = !state.image.composed;
    if first {
        let _ = host.mod_image(IMG as u32, IMG as u32, pixels);
    } else {
        let mut tile = vec![0u8; TILE * TILE * 4];
        for index in changed_tiles {
            let tx = (index % 4) as usize;
            let ty = (index / 4) as usize;
            for row in 0..TILE {
                let from = ((ty * TILE + row) * IMG + tx * TILE) * 4;
                let to = row * TILE * 4;
                tile[to..to + TILE * 4].copy_from_slice(&pixels[from..from + TILE * 4]);
            }
            let _ = host.mod_image_patch(
                IMG as u32,
                IMG as u32,
                (tx * TILE) as u32,
                (ty * TILE) as u32,
                TILE as u32,
                TILE as u32,
                &tile,
            );
        }
    }
    state.image.composed = true;
    state.image.composed_at = now;
}

// ---------------------------------------------------------------------------
// Hooks
// ---------------------------------------------------------------------------

/// The mod's hooks: a unit struct; all state lives in `STATE`.
#[derive(Default)]
pub struct WorldMap;

#[mod_api::horizon_mod]
impl Hooks for WorldMap {
    fn register(&self, registrar: &mut dyn Registrar, _: &RegistrationContext) {
        let _ = registrar.register_key_mapping(
            KeyRegistration::new(KEY_MAP, "key.keyboard.m").label("World Map"),
        );
        let _ = registrar.register_setting(SettingSpec::toggle(
            "fair_play",
            "worldmap.setting.fair_play",
            false,
        ));
    }

    /// Drive the map: the key that opens it, one chunk of scanning a tick, the image, the save.
    fn client_tick_pre(&self, host: &mut dyn ClientHost, _: &mut ClientTickPreEvent) {
        if CLOSE_REQUIRED.swap(false, Ordering::Relaxed) {
            host.mod_screen_close(MOD);
        }
        if host.consume_click(MOD, KEY_MAP) {
            if host.mod_screen() == Some(MOD) {
                host.mod_screen_close(MOD);
            } else if host.mod_screen_open(MOD) {
                with_state(|state| {
                    state.view.follow = true;
                    mark_all(&mut state.image);
                });
            }
        }
        let Some(player) = host.local_player() else {
            return;
        };
        let Some(position) = player.entity().position(&*host) else {
            return;
        };
        let fair = is_fair(&*host);
        let health = host
            .living(player.entity())
            .and_then(|living| living.health(&*host));
        with_state(|state| {
            state.tick = state.tick.wrapping_add(1);
            enter_dimension(host, state);
            if fair && state.view.cave {
                state.view.cave = false;
                mark_all(&mut state.image);
            }
            let centre = (
                (position[0] / 16.0).floor() as i32,
                (position[2] / 16.0).floor() as i32,
            );
            let feet = position[1].floor() as i32;
            if state.view.follow {
                state.view.centre_x = position[0].floor();
                state.view.centre_z = position[2].floor();
            }
            // The death marker: one per death, cleared when the player is alive again.
            if let Some(health) = health {
                let previous = state.health.replace(health);
                if health <= 0.0 && !state.died {
                    state.died = true;
                    state.waypoints.push(Waypoint {
                        name: "Death".to_owned(),
                        x: position[0].floor() as i32,
                        y: feet,
                        z: position[2].floor() as i32,
                        colour: WAYPOINT_COLOURS[0],
                    });
                    if let Some(dimension) = state.dimension.as_ref() {
                        save_waypoints(&*host, dimension, &state.waypoints);
                    }
                } else if health > 0.0 && state.died {
                    state.died = false;
                }
                let _ = previous;
            }
            scan(host, state, centre, feet);
            compose(host, state);
            let now = host.millis();
            if now.saturating_sub(state.saved_at) > SAVE_MS {
                state.saved_at = now;
                if let Some(dimension) = state.dimension.as_mut()
                    && !dimension.dirty.is_empty()
                {
                    save(&*host, dimension);
                }
            }
            // The cave manifest lists every sampled chunk, so it is written rarely.
            if state.cave_dirty && now.saturating_sub(state.cave_saved_at) > MANIFEST_MS {
                state.cave_dirty = false;
                state.cave_saved_at = now;
                if let Some(dimension) = state.dimension.as_ref() {
                    save_manifest(&*host, dimension);
                }
            }
        });
    }

    /// Draw the panel over this mod's own screen.
    fn screen_render_post(&self, host: &dyn ClientHost, event: &mut ScreenRenderPostEvent<'_>) {
        if host.mod_screen() != Some(MOD) {
            return;
        }
        let [width, height] = event.draw.size();
        let (left, top, side) = panel(width, height);
        let draw = &mut *event.draw;
        draw.fill([0.0, 0.0, width, height], 0xE0_10_10_14);
        draw.fill([left - 2.0, top - 2.0, side + 4.0, side + 4.0], 0xFF_2A_2A_32);
        let guard = STATE.lock().unwrap();
        let Some(state) = guard.as_ref() else {
            return;
        };
        let level = state.view.level.min(LEVEL_BLOCKS.len() - 1);
        let quarter = side / 4.0;
        if draw.push_clip([left, top, side, side]).is_ok() {
            for index in 0..16 {
                let tx = (index % 4) as f32;
                let ty = (index / 4) as f32;
                // The panel shows the image's tile grid, slid under the player.
                let (anchor_x, anchor_z, per_block) = {
                    let span = f64::from(span_blocks(level));
                    (
                        f64::from(state.image.origin.0) + span / 2.0,
                        f64::from(state.image.origin.1) + span / 2.0,
                        f64::from(side) / span,
                    )
                };
                let shift_x = ((state.view.centre_x - anchor_x) * per_block) as f32;
                let shift_z = ((state.view.centre_z - anchor_z) * per_block) as f32;
                let src = [tx * TILE as f32, ty * TILE as f32, TILE as f32, TILE as f32];
                let dst = [
                    left + tx * quarter - shift_x,
                    top + ty * quarter - shift_z,
                    quarter,
                    quarter,
                ];
                let _ = draw.sprite(SPRITE, src, dst, None);
            }
            // Waypoints, sized in screen pixels.
            for point in &state.waypoints {
                let (px, py) = block_to_panel(
                    &state.view,
                    &state.image,
                    left,
                    top,
                    side,
                    f64::from(point.x) + 0.5,
                    f64::from(point.z) + 0.5,
                );
                if px < left - 8.0 || px > left + side + 8.0 || py < top - 8.0 || py > top + side + 8.0 {
                    continue;
                }
                draw.fill([px - 2.0, py - 2.0, 5.0, 5.0], point.colour);
                if level >= LEVEL_FIRST {
                    draw.text(&point.name, [px + 5.0, py - 3.0], point.colour, true);
                }
            }
            let _ = draw.pop_clip();
        }
        // The player's own marker, at the panel's centre.
        let centre = [left + side / 2.0, top + side / 2.0];
        draw.fill([centre[0] - 3.0, centre[1] - 3.0, 7.0, 7.0], 0xFF_FF_FF_FF);
        draw.fill([centre[0] - 1.0, centre[1] - 1.0, 3.0, 3.0], 0xFF_11_11_11);

        let fair = is_fair(host);
        let dimension = state.dimension.as_ref().map_or("", |d| d.name.as_str());
        let world = state.dimension.as_ref().map_or("", |d| d.world.as_str());
        let mode = match (state.view.cave, fair) {
            (_, true) => "fair play",
            (true, false) => "cave",
            (false, false) => "surface",
        };
        let zoom = match level {
            0 => "1 px/blk",
            1 => "2 blk/px",
            _ => "4 blk/px",
        };
        let header = format!(
            "World Map  {world}  {dimension}  {}, {}  {zoom}  {mode}",
            state.view.centre_x as i32, state.view.centre_z as i32
        );
        let text_width = draw.text_width(&header);
        draw.text(
            &header,
            [(width - text_width) / 2.0, top - 18.0],
            0xFF_FF_FF_FF,
            true,
        );
        let footer = if state.view.cave {
            let (sampled, floor) = cave_progress(state.dimension.as_ref());
            format!(
                "cave: {sampled} chunks, {floor} floors   {} waypoints   V off   C centre   M close",
                state.waypoints.len()
            )
        } else {
            format!(
                "{} waypoints   N add   X remove   V cave   C centre   M close",
                state.waypoints.len()
            )
        };
        let text_width = draw.text_width(&footer);
        draw.text(
            &footer,
            [(width - text_width) / 2.0, top + side + 8.0],
            0xFF_C8_C8_D0,
            true,
        );
        // A scale bar, 64 or 128 blocks wide.
        let per_block = f64::from(side) / f64::from(span_blocks(level));
        let bar_blocks: i32 = if span_blocks(level) >= 2048 { 128 } else { 64 };
        let bar = (f64::from(bar_blocks) * per_block) as f32;
        draw.fill([left, top + side - 8.0, bar, 2.0], 0xE0_FF_FF_FF);
        draw.text(
            &format!("{bar_blocks}"),
            [left, top + side - 20.0],
            0xE0_FF_FF_FF,
            true,
        );
        // The block under the cursor, unless fair play hides it.
        let [mouse_x, mouse_y] = event.screen.mouse;
        let inside = mouse_x >= left && mouse_x < left + side && mouse_y >= top && mouse_y < top + side;
        if !fair && inside {
            let (block_x, block_z) =
                panel_to_block(&state.view, &state.image, left, top, side, [mouse_x, mouse_y]);
            let label = format!("{block_x}, {block_z}");
            let label_width = draw.text_width(&label);
            draw.fill(
                [mouse_x + 8.0, mouse_y - 6.0, label_width + 6.0, 12.0],
                0xC0_00_00_00,
            );
            draw.text(&label, [mouse_x + 11.0, mouse_y - 4.0], 0xFF_FF_FF_FF, false);
        }
    }

    /// Waypoint beams in the world, so a marked place can be walked to.
    fn submit_custom_geometry(
        &self,
        host: &dyn ClientHost,
        event: &mut SubmitCustomGeometryEvent<'_>,
    ) {
        if is_fair(host) || host.mod_screen() == Some(MOD) {
            // Fair play hides what the world does not show; the panel covers the screen anyway.
            return;
        }
        let Some(player) = host.local_player() else {
            return;
        };
        let Some(position) = player.entity().position(host) else {
            return;
        };
        let guard = STATE.lock().unwrap();
        let Some(state) = guard.as_ref() else {
            return;
        };
        let mut lines = Vec::new();
        for point in state.waypoints.iter().take(64) {
            let dx = f64::from(point.x) - position[0];
            let dz = f64::from(point.z) - position[2];
            if dx * dx + dz * dz > BEAM_RANGE * BEAM_RANGE {
                continue;
            }
            let base = f64::from(point.y) + 0.1;
            lines.push(WorldLine::new(
                [f64::from(point.x) + 0.5, base, f64::from(point.z) + 0.5],
                [
                    f64::from(point.x) + 0.5,
                    base + BEAM_HEIGHT,
                    f64::from(point.z) + 0.5,
                ],
                point.colour,
                2.0,
                WorldDepth::ThroughWalls,
            ));
        }
        if !lines.is_empty() {
            let _ = event.draw.lines(&lines);
        }
    }

    /// Drag the map.
    fn screen_mouse_dragged_pre(
        &self,
        host: &dyn ClientHost,
        event: &mut ScreenMouseDraggedPreEvent<'_>,
    ) -> Flow {
        if host.mod_screen() != Some(MOD) || event.screen.id != "mod" {
            return Flow::Continue;
        }
        let [x, y, width, height] = event.screen.rect;
        let _ = (x, y);
        let (_, _, side) = panel(width, height);
        with_state(|state| {
            let blocks_per_pixel = f64::from(span_blocks(state.view.level)) / f64::from(side);
            state.view.centre_x -= f64::from(event.delta[0]) * blocks_per_pixel;
            state.view.centre_z -= f64::from(event.delta[1]) * blocks_per_pixel;
            state.view.follow = false;
        });
        Flow::Cancel
    }

    /// Zoom the map through its four detail levels.
    fn screen_mouse_scrolled_pre(
        &self,
        host: &dyn ClientHost,
        event: &mut ScreenMouseScrolledPreEvent<'_>,
    ) -> Flow {
        if host.mod_screen() != Some(MOD) || event.screen.id != "mod" {
            return Flow::Continue;
        }
        with_state(|state| {
            if event.scroll[1] > 0.0 {
                state.view.level = (state.view.level + 1).min(LEVEL_BLOCKS.len() - 1);
            } else if event.scroll[1] < 0.0 {
                state.view.level = state.view.level.saturating_sub(1);
            }
            mark_all(&mut state.image);
        });
        Flow::Cancel
    }

    /// `M` closes, `C` re-centres, `V` toggles cave mode, `N` adds a waypoint under the cursor,
    /// `X` removes the nearest one.
    fn screen_key_pressed_pre(
        &self,
        host: &dyn ClientHost,
        event: &mut ScreenKeyPressedPreEvent<'_>,
    ) -> Flow {
        if host.mod_screen() != Some(MOD) || event.screen.id != "mod" {
            return Flow::Continue;
        }
        let [x, y, width, height] = event.screen.rect;
        let _ = (x, y);
        let (left, top, side) = panel(width, height);
        let feet = host
            .local_player()
            .and_then(|player| player.entity().position(host))
            .map_or(64, |position| position[1].floor() as i32);
        match event.key {
            // The key hook has no mutable host: the next tick closes the screen.
            "key.keyboard.m" => CLOSE_REQUIRED.store(true, Ordering::Relaxed),
            "key.keyboard.c" => with_state(|state| {
                state.view.follow = true;
                mark_all(&mut state.image);
            }),
            "key.keyboard.v" => {
                if is_fair(host) {
                    return Flow::Cancel;
                }
                with_state(|state| {
                    state.view.cave = !state.view.cave;
                    state.queue.clear();
                    mark_all(&mut state.image);
                });
            }
            "key.keyboard.n" => {
                let cursor = event.screen.mouse;
                with_state(|state| {
                    let (block_x, block_z) =
                        panel_to_block(&state.view, &state.image, left, top, side, cursor);
                    let colour = WAYPOINT_COLOURS[state.waypoints.len() % WAYPOINT_COLOURS.len()];
                    state.waypoints.push(Waypoint {
                        name: format!("WP{}", state.waypoints.len() + 1),
                        x: block_x,
                        y: feet,
                        z: block_z,
                        colour,
                    });
                    if let Some(dimension) = state.dimension.as_ref() {
                        save_waypoints(host, dimension, &state.waypoints);
                    }
                });
            }
            "key.keyboard.x" => {
                let cursor = event.screen.mouse;
                with_state(|state| {
                    let (block_x, block_z) =
                        panel_to_block(&state.view, &state.image, left, top, side, cursor);
                    // Within eight blocks of the cursor: the marker is a few pixels wide.
                    let mut best: Option<(usize, f64)> = None;
                    for (index, point) in state.waypoints.iter().enumerate() {
                        let away = distance(point, f64::from(block_x) + 0.5, f64::from(block_z) + 0.5);
                        if away <= 64.0 && best.is_none_or(|(_, closest)| away < closest) {
                            best = Some((index, away));
                        }
                    }
                    if let Some((index, _)) = best {
                        // Swap with the last and pop: `swap_remove` inlines an assertion whose
                        // std instantiation is not in the shipped std member.
                        let last = state.waypoints.len() - 1;
                        state.waypoints.swap(index, last);
                        state.waypoints.pop();
                        if let Some(dimension) = state.dimension.as_ref() {
                            save_waypoints(host, dimension, &state.waypoints);
                        }
                    }
                });
            }
            _ => return Flow::Continue,
        }
        Flow::Cancel
    }
}

/// How much of the cave layer is sampled, and how much of that found a floor.
fn cave_progress(dimension: Option<&Dimension>) -> (usize, usize) {
    let Some(dimension) = dimension else {
        return (0, 0);
    };
    let mut sampled = 0;
    let mut floor = 0;
    for tile in dimension.tiles.values() {
        if let Some(cave) = &tile.cave {
            sampled += 1;
            if cave.iter().any(|value| *value != 0) {
                floor += 1;
            }
        }
    }
    (sampled, floor)
}

/// Whether the player turned fair play on.
fn is_fair(host: &dyn ClientHost) -> bool {
    host.setting(MOD, "fair_play")
        .is_some_and(|value| value == "true" || value == "1")
}
