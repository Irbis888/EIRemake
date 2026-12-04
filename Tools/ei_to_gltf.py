"""Convert Evil Islands figures (EIrepack COLLADA + per-part .anm.yaml) to binary glTF.

The DAE files hold a hierarchy of rigid parts (no skin, no animations). Animations live in
SourceData/EvilIslands/Animation/<Model>/<action>/<part>.anm.yaml and are matched to a DAE
through its <title> (the original figure name, e.g. unmoba2 -> unmoba2.adb.yaml).
Every action becomes a named glTF animation that drives the part nodes directly.

Examples:
    python Tools/ei_to_gltf.py                                   # all figures, .glb next to each .dae
    python Tools/ei_to_gltf.py Assets/EvilIslands/Figures/Banshee
    python Tools/ei_to_gltf.py --out-dir Build/Gltf --embed-textures
"""

import argparse
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FIGURES = ROOT / 'Assets' / 'EvilIslands' / 'Figures'
DEFAULT_ANIMATIONS = ROOT / 'SourceData' / 'EvilIslands' / 'Animation'

FLOAT, UINT16, UINT32 = 5126, 5123, 5125
ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963


# ---------------------------------------------------------------- math

def mat_mul(a, b):
    return [[sum(a[r][k] * b[k][c] for k in range(4)) for c in range(4)] for r in range(4)]


def mat_identity():
    return [[1.0 if r == c else 0.0 for c in range(4)] for r in range(4)]


def mat_translate(x, y, z):
    m = mat_identity()
    m[0][3], m[1][3], m[2][3] = x, y, z
    return m


def mat_scale(x, y, z):
    m = mat_identity()
    m[0][0], m[1][1], m[2][2] = x, y, z
    return m


def quat_axis_angle(x, y, z, degrees):
    length = math.sqrt(x * x + y * y + z * z)
    if length < 1e-12 or abs(degrees) < 1e-12:
        return [0.0, 0.0, 0.0, 1.0]
    half = math.radians(degrees) / 2
    s = math.sin(half) / length
    return [x * s, y * s, z * s, math.cos(half)]


def mat_from_quat(q):
    x, y, z, w = q
    m = mat_identity()
    m[0][0:3] = [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)]
    m[1][0:3] = [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)]
    m[2][0:3] = [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]
    return m


def quat_from_mat3(m):
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0:
        s = 0.5 / math.sqrt(trace + 1)
        q = [(m[2][1] - m[1][2]) * s, (m[0][2] - m[2][0]) * s, (m[1][0] - m[0][1]) * s, 0.25 / s]
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = 2 * math.sqrt(1 + m[0][0] - m[1][1] - m[2][2])
        q = [0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s, (m[2][1] - m[1][2]) / s]
    elif m[1][1] > m[2][2]:
        s = 2 * math.sqrt(1 + m[1][1] - m[0][0] - m[2][2])
        q = [(m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s, (m[0][2] - m[2][0]) / s]
    else:
        s = 2 * math.sqrt(1 + m[2][2] - m[0][0] - m[1][1])
        q = [(m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s, (m[1][0] - m[0][1]) / s]
    return quat_normalize(q)


def quat_normalize(q):
    length = math.sqrt(sum(c * c for c in q))
    if length < 1e-12:
        return [0.0, 0.0, 0.0, 1.0]
    return [c / length for c in q]


def decompose(m):
    t = [m[0][3], m[1][3], m[2][3]]
    s = [math.sqrt(m[0][c] ** 2 + m[1][c] ** 2 + m[2][c] ** 2) for c in range(3)]
    det = (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
           - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
           + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
    if det < 0:
        s[0] = -s[0]
    r = [[m[row][c] / s[c] if abs(s[c]) > 1e-12 else 0.0 for c in range(3)] for row in range(3)]
    return t, quat_from_mat3(r), s


# ---------------------------------------------------------------- binary buffer

class Builder:
    def __init__(self):
        self.data = bytearray()
        self.views = []
        self.accessors = []

    def view(self, payload, target=None):
        while len(self.data) % 4:
            self.data.append(0)
        view = {'buffer': 0, 'byteOffset': len(self.data), 'byteLength': len(payload)}
        if target:
            view['target'] = target
        self.data += payload
        self.views.append(view)
        return len(self.views) - 1

    def floats(self, rows, kind, target=None, bounds=False):
        width = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[kind]
        flat = [v for row in rows for v in row] if width > 1 else list(rows)
        accessor = {
            'bufferView': self.view(struct.pack(f'<{len(flat)}f', *flat), target),
            'componentType': FLOAT, 'count': len(flat) // width, 'type': kind,
        }
        if bounds:
            columns = [flat[i::width] for i in range(width)]
            accessor['min'] = [min(c) for c in columns]
            accessor['max'] = [max(c) for c in columns]
        self.accessors.append(accessor)
        return len(self.accessors) - 1

    def indices(self, values, vertex_count):
        wide = vertex_count > 65535
        payload = struct.pack(f'<{len(values)}{"I" if wide else "H"}', *values)
        self.accessors.append({
            'bufferView': self.view(payload, ELEMENT_ARRAY_BUFFER),
            'componentType': UINT32 if wide else UINT16, 'count': len(values), 'type': 'SCALAR',
        })
        return len(self.accessors) - 1


# ---------------------------------------------------------------- COLLADA

def local_name(element):
    return element.tag.rsplit('}', 1)[-1]


def children(element, name):
    return [c for c in element if local_name(c) == name]


def child(element, name):
    found = children(element, name)
    return found[0] if found else None


def numbers(text):
    return [float(v) for v in (text or '').split()]


class Collada:
    def __init__(self, path):
        self.path = path
        self.root = ET.parse(path).getroot()
        self.by_id = {}
        for element in self.root.iter():
            if 'id' in element.attrib:
                self.by_id.setdefault(element.attrib['id'], element)
        asset = child(self.root, 'asset')
        self.title = (child(asset, 'title').text or '').strip() if asset is not None and child(asset, 'title') is not None else ''
        up = child(asset, 'up_axis') if asset is not None else None
        self.up_axis = (up.text or 'Y_UP').strip() if up is not None else 'Y_UP'
        unit = child(asset, 'unit') if asset is not None else None
        self.meter = float(unit.attrib.get('meter', 1)) if unit is not None else 1.0

    def ref(self, url):
        return self.by_id.get(url.lstrip('#'))

    def geometry(self, geometry):
        """Return [(material_symbol, positions, normals, uvs, position_indices, indices)] per primitive."""
        mesh = child(geometry, 'mesh')
        local = {e.attrib['id']: e for e in mesh.iter() if 'id' in e.attrib}

        def source(url):
            element = local.get(url.lstrip('#'))
            if element is None:
                element = self.ref(url)
            accessor = element.find('.//{*}accessor')
            stride = int(accessor.attrib.get('stride', 1))
            values = numbers(element.find('.//{*}float_array').text)
            return [values[i:i + stride] for i in range(0, len(values) - stride + 1, stride)]

        primitives = []
        for group in mesh:
            kind = local_name(group)
            if kind not in ('triangles', 'polylist', 'polygons'):
                continue
            inputs = {}
            stride = 0
            for item in children(group, 'input'):
                offset = int(item.attrib['offset'])
                stride = max(stride, offset + 1)
                semantic = item.attrib['semantic']
                if semantic == 'VERTEX':
                    vertices = local.get(item.attrib['source'].lstrip('#'))
                    if vertices is None:
                        vertices = self.ref(item.attrib['source'])
                    for vertex_input in children(vertices, 'input'):
                        inputs.setdefault(vertex_input.attrib['semantic'], (offset, source(vertex_input.attrib['source'])))
                elif semantic == 'TEXCOORD' and 'TEXCOORD' in inputs:
                    continue
                else:
                    inputs[semantic] = (offset, source(item.attrib['source']))
            if 'POSITION' not in inputs:
                continue

            if kind == 'polygons':
                polygons = [[int(v) for v in (p.text or '').split()] for p in children(group, 'p')]
                counts = [len(p) // stride for p in polygons]
                flat = [v for p in polygons for v in p]
            else:
                p = child(group, 'p')
                flat = [int(v) for v in (p.text or '').split()] if p is not None else []
                vcount = child(group, 'vcount')
                counts = [int(v) for v in (vcount.text or '').split()] if vcount is not None else [3] * (len(flat) // (3 * stride))

            corners = [tuple(flat[i:i + stride]) for i in range(0, len(flat), stride)]
            triangles = []
            cursor = 0
            for count in counts:
                polygon = corners[cursor:cursor + count]
                cursor += count
                for i in range(1, count - 1):
                    triangles += [polygon[0], polygon[i], polygon[i + 1]]

            remap, positions, normals, uvs, position_indices, indices = {}, [], [], [], [], []
            p_offset, p_source = inputs['POSITION']
            for corner in triangles:
                if corner not in remap:
                    remap[corner] = len(positions)
                    position_indices.append(corner[p_offset])
                    positions.append(p_source[corner[p_offset]][:3])
                    if 'NORMAL' in inputs:
                        offset, values = inputs['NORMAL']
                        normals.append(values[corner[offset]][:3])
                    if 'TEXCOORD' in inputs:
                        offset, values = inputs['TEXCOORD']
                        uvs.append(values[corner[offset]][:2])
                indices.append(remap[corner])
            primitives.append({
                'material': group.attrib.get('material'), 'positions': positions, 'normals': normals,
                'uvs': uvs, 'position_indices': position_indices, 'indices': indices,
                'position_count': len(p_source),
            })
        return primitives

    def material(self, material_id):
        """Return (texture path or None, rgba factor, double_sided) for a library material id."""
        material = self.by_id.get(material_id)
        if material is None:
            return None, [1, 1, 1, 1], False
        effect = self.ref(child(material, 'instance_effect').attrib['url'])
        params = {p.attrib.get('sid'): p for p in effect.iter() if local_name(p) == 'newparam'}
        diffuse = effect.find('.//{*}diffuse')
        image_path, factor = None, [1.0, 1.0, 1.0, 1.0]
        if diffuse is not None:
            texture = child(diffuse, 'texture')
            color = child(diffuse, 'color')
            if texture is not None:
                image_id = texture.attrib['texture']
                sampler = params.get(image_id)
                if sampler is not None:
                    surface = params.get(sampler.find('.//{*}source').text.strip())
                    image_id = surface.find('.//{*}init_from').text.strip() if surface is not None else image_id
                image = self.by_id.get(image_id)
                if image is not None:
                    image_path = child(image, 'init_from').text.strip()
            elif color is not None:
                factor = numbers(color.text)[:4] + [1.0] * (4 - len(numbers(color.text)[:4]))
        double = effect.find('.//{*}double_sided')
        return image_path, factor, double is not None and double.text.strip() == '1'


def node_matrix(node, meter):
    m = mat_identity()
    for item in node:
        kind = local_name(item)
        values = numbers(item.text)
        if kind == 'translate':
            m = mat_mul(m, mat_translate(*(v * meter for v in values)))
        elif kind == 'rotate':
            m = mat_mul(m, mat_from_quat(quat_axis_angle(*values)))
        elif kind == 'scale':
            m = mat_mul(m, mat_scale(*values))
        elif kind == 'matrix':
            rows = [values[r * 4:r * 4 + 4] for r in range(4)]
            rows[0][3] *= meter
            rows[1][3] *= meter
            rows[2][3] *= meter
            m = mat_mul(m, rows)
    return m


# ---------------------------------------------------------------- EI animation data

VALUE = re.compile(r'([wxyz]):\s*(\S+)')
FRAME_START = re.compile(r'^\s*-\s+-\s', re.M)


def parse_anm(path):
    text = path.read_text(encoding='utf-8')
    rotation_part, _, rest = text.partition('translation_frames_count:')
    translation_part, _, morph_part = rest.partition('morphing_frames_count:')

    rotations = []
    current = {}
    for key, value in VALUE.findall(rotation_part.partition('rotation_frames:')[2]):
        current[key] = float(value)
        if len(current) == 4:
            rotations.append((current['w'], current['x'], current['y'], current['z']))
            current = {}

    values = [float(v) for _, v in VALUE.findall(translation_part.partition('translation_frames:')[2])]
    translations = [tuple(values[i:i + 3]) for i in range(0, len(values) - 2, 3)]

    morphs = []
    body = morph_part.partition('morphing_frames:')[2]
    if body.strip():
        starts = [m.start() for m in FRAME_START.finditer(body)] + [len(body)]
        for a, b in zip(starts, starts[1:]):
            values = [float(v) for _, v in VALUE.findall(body[a:b])]
            morphs.append([tuple(values[i:i + 3]) for i in range(0, len(values) - 2, 3)])
    return rotations, translations, morphs


def parse_adb(path):
    actions = {}
    current = None
    for line in path.read_text(encoding='utf-8').splitlines():
        match = re.match(r'\s*-\s+action_name:\s*"?([^"]+)"?\s*$', line)
        if match:
            current = actions.setdefault(match.group(1), {})
            continue
        match = re.match(r'\s{4}(\w+):\s*(\S.*)$', line)
        if current is not None and match and match.group(1) != 'type':
            key, value = match.groups()
            value = value.strip().strip('"')
            try:
                value = int(value)
            except ValueError:
                try:
                    value = float(value)
                except ValueError:
                    pass
            current[key] = value
    return actions


def find_animation_set(animation_root, figure):
    if not figure or not animation_root or not animation_root.is_dir():
        return None
    for adb in animation_root.rglob(f'{figure}.adb.yaml'):
        return adb
    return None


# ---------------------------------------------------------------- conversion

def png_has_alpha(path):
    try:
        with open(path, 'rb') as stream:
            header = stream.read(26)
        return header[:8] == b'\x89PNG\r\n\x1a\n' and header[25] in (4, 6)
    except OSError:
        return False


class Converter:
    def __init__(self, options):
        self.options = options

    def convert(self, dae_path, out_path):
        dae = Collada(dae_path)
        builder = Builder()
        gltf = {
            'asset': {'version': '2.0', 'generator': 'EIRemake ei_to_gltf.py'},
            'scene': 0, 'scenes': [{'name': dae.title or dae_path.stem, 'nodes': []}],
            'nodes': [], 'meshes': [], 'materials': [], 'textures': [], 'images': [], 'samplers': [],
        }
        warnings = []
        material_cache, mesh_cache = {}, {}
        mesh_morph_source = {}  # mesh index -> primitive data needed for morph targets
        node_names = {}
        parent_of = {}

        def material_index(material_id):
            if material_id in material_cache:
                return material_cache[material_id]
            image_path, factor, double_sided = dae.material(material_id)
            pbr = {'baseColorFactor': factor, 'metallicFactor': 0.0, 'roughnessFactor': 1.0}
            material = {'name': material_id or 'material', 'pbrMetallicRoughness': pbr}
            if double_sided:
                material['doubleSided'] = True
            if image_path:
                image_file = (dae_path.parent / image_path).resolve()
                if image_file.is_file():
                    if not gltf['samplers']:
                        gltf['samplers'].append({'magFilter': 9729, 'minFilter': 9987, 'wrapS': 10497, 'wrapT': 10497})
                    if self.options.embed_textures:
                        image = {'bufferView': builder.view(image_file.read_bytes()), 'mimeType': 'image/png'}
                    else:
                        image = {'uri': Path(os.path.relpath(image_file, out_path.parent)).as_posix()}
                    image['name'] = image_file.stem
                    gltf['images'].append(image)
                    gltf['textures'].append({'sampler': 0, 'source': len(gltf['images']) - 1})
                    pbr['baseColorTexture'] = {'index': len(gltf['textures']) - 1}
                    if png_has_alpha(image_file):
                        material['alphaMode'] = 'MASK'
                        material['alphaCutoff'] = 0.5
                else:
                    warnings.append(f'texture not found: {image_path}')
            gltf['materials'].append(material)
            material_cache[material_id] = len(gltf['materials']) - 1
            return material_cache[material_id]

        def mesh_index(instance):
            url = instance.attrib['url']
            bindings = {m.attrib['symbol']: m.attrib['target'].lstrip('#')
                        for m in instance.iter() if local_name(m) == 'instance_material'}
            key = (url, tuple(sorted(bindings.items())))
            if key in mesh_cache:
                return mesh_cache[key]
            geometry = dae.ref(url)
            primitives = []
            sources = []
            for data in dae.geometry(geometry):
                if not data['indices']:
                    continue
                positions = [[v * dae.meter for v in p] for p in data['positions']]
                attributes = {'POSITION': builder.floats(positions, 'VEC3', ARRAY_BUFFER, bounds=True)}
                if data['normals']:
                    normals = [quat_normalize(n + [0.0])[:3] if any(n) else [0.0, 0.0, 1.0] for n in data['normals']]
                    attributes['NORMAL'] = builder.floats(normals, 'VEC3', ARRAY_BUFFER)
                if data['uvs']:
                    uvs = [[u, 1.0 - v] if self.options.flip_v else [u, v] for u, v in data['uvs']]
                    attributes['TEXCOORD_0'] = builder.floats(uvs, 'VEC2', ARRAY_BUFFER)
                primitive = {'attributes': attributes, 'indices': builder.indices(data['indices'], len(positions)), 'mode': 4}
                symbol = data['material']
                primitive['material'] = material_index(bindings.get(symbol, symbol))
                primitives.append(primitive)
                sources.append(data)
            if not primitives:
                mesh_cache[key] = None
                return None
            gltf['meshes'].append({'name': geometry.attrib.get('name', url.lstrip('#')), 'primitives': primitives})
            mesh_cache[key] = len(gltf['meshes']) - 1
            mesh_morph_source[mesh_cache[key]] = sources
            return mesh_cache[key]

        def add_node(element, parent):
            kids = children(element, 'node')
            geometries = children(element, 'instance_geometry')
            if not kids and not geometries and not self.options.keep_empty:
                return None  # lights, cameras and other helpers
            t, r, s = decompose(node_matrix(element, dae.meter))
            node = {'name': element.attrib.get('name') or element.attrib.get('id')}
            if any(abs(v) > 1e-9 for v in t):
                node['translation'] = t
            if abs(r[3]) < 1 - 1e-9:
                node['rotation'] = r
            if any(abs(v - 1) > 1e-9 for v in s):
                node['scale'] = s
            gltf['nodes'].append(node)
            index = len(gltf['nodes']) - 1
            node_names.setdefault(node['name'], index)
            parent_of[index] = parent
            meshes = [m for m in (mesh_index(g) for g in geometries) if m is not None]
            child_indices = []
            if meshes:
                node['mesh'] = meshes[0]
                for extra in meshes[1:]:  # several geometries on one node: one child node per extra mesh
                    gltf['nodes'].append({'name': f'{node["name"]}_mesh{len(child_indices)}', 'mesh': extra})
                    child_indices.append(len(gltf['nodes']) - 1)
            for kid in kids:
                kid_index = add_node(kid, index)
                if kid_index is not None:
                    child_indices.append(kid_index)
            if child_indices:
                node['children'] = child_indices
            return index

        scene_ref = self.root_scene(dae)
        roots = [i for i in (add_node(n, None) for n in children(scene_ref, 'node')) if i is not None]
        if dae.up_axis == 'Z_UP' and not self.options.keep_z_up:
            gltf['nodes'].append({'name': 'Z_UP_to_Y_UP', 'rotation': [-math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)], 'children': roots})
            roots = [len(gltf['nodes']) - 1]
        elif dae.up_axis == 'X_UP' and not self.options.keep_z_up:
            gltf['nodes'].append({'name': 'X_UP_to_Y_UP', 'rotation': [0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)], 'children': roots})
            roots = [len(gltf['nodes']) - 1]
        gltf['scenes'][0]['nodes'] = roots

        stats = {'animations': 0}
        if not self.options.no_animations:
            adb = find_animation_set(self.options.animation_root, dae.title)
            if adb:
                self.add_animations(gltf, builder, adb, node_names, parent_of, mesh_morph_source, dae.meter, warnings, stats)

        for key in ('meshes', 'materials', 'textures', 'images', 'samplers'):
            if not gltf[key]:
                del gltf[key]
        if not gltf.get('animations'):
            gltf.pop('animations', None)
        gltf['bufferViews'] = builder.views
        gltf['accessors'] = builder.accessors
        gltf['buffers'] = [{'byteLength': len(builder.data)}]
        write_glb(out_path, gltf, bytes(builder.data))
        return stats, warnings

    @staticmethod
    def root_scene(dae):
        scene = child(dae.root, 'scene')
        instance = child(scene, 'instance_visual_scene') if scene is not None else None
        if instance is not None:
            return dae.ref(instance.attrib['url'])
        return dae.root.find('.//{*}visual_scene')

    def add_animations(self, gltf, builder, adb, node_names, parent_of, mesh_morph_source, meter, warnings, stats):
        options = self.options
        actions_meta = parse_adb(adb)
        action_dirs = sorted(d for d in adb.parent.iterdir() if d.is_dir() and any(d.glob('*.anm.yaml')))
        times_cache = {}
        missing_parts = set()

        def times(count):
            if count not in times_cache:
                times_cache[count] = builder.floats([i / options.fps for i in range(count)], 'SCALAR', bounds=True)
            return times_cache[count]

        # Morph data first: every frame of every action becomes one target, driven by one-hot weights.
        parsed = {}
        for action_dir in action_dirs:
            parsed[action_dir.name] = {f.name[:-len('.anm.yaml')]: parse_anm(f) for f in sorted(action_dir.glob('*.anm.yaml'))}

        morph_plan = {}  # node index -> {action: (first target, frame count)}
        morph_mismatch = set()
        if not options.no_morph:
            targets_by_mesh = {}
            for action, parts in parsed.items():
                for part, (_, _, morphs) in parts.items():
                    node = node_names.get(part)
                    mesh = gltf['nodes'][node].get('mesh') if node is not None else None
                    if mesh is None or not morphs:
                        continue
                    peak = max(abs(c) for frame in morphs for v in frame for c in v)
                    if peak * meter < options.morph_threshold:
                        continue
                    sources = mesh_morph_source[mesh]
                    if any(len(morphs[0]) != s['position_count'] for s in sources):
                        morph_mismatch.add(part)  # DAE vertex order differs from the FIG one: cannot map
                        continue
                    frames = targets_by_mesh.setdefault((node, mesh), [])
                    morph_plan.setdefault(node, {})[action] = (len(frames), len(morphs))
                    frames.extend(morphs)
            for (node, mesh), frames in targets_by_mesh.items():
                for primitive, source in zip(gltf['meshes'][mesh]['primitives'], mesh_morph_source[mesh]):
                    primitive['targets'] = [
                        {'POSITION': builder.floats([[c * meter for c in frame[i]] for i in source['position_indices']], 'VEC3', ARRAY_BUFFER, bounds=True)}
                        for frame in frames
                    ]
                gltf['meshes'][mesh]['weights'] = [0.0] * len(frames)
                gltf['meshes'][mesh].setdefault('extras', {})['targetNames'] = [f'frame{i}' for i in range(len(frames))]

        animations = []
        for action, parts in parsed.items():
            animated = {node_names[p]: data for p, data in parts.items() if p in node_names}
            missing_parts.update(p for p in parts if p not in node_names)
            channels, samplers = [], []

            def channel(node, path, output, count, interpolation='LINEAR'):
                samplers.append({'input': times(count), 'output': output, 'interpolation': interpolation})
                channels.append({'sampler': len(samplers) - 1, 'target': {'node': node, 'path': path}})

            for node, (rotations, translations, _) in animated.items():
                if rotations:
                    quats, previous = [], None
                    for w, x, y, z in rotations:
                        q = quat_normalize([-x, -y, -z, w] if options.conjugate else [x, y, z, w])
                        if previous and sum(a * b for a, b in zip(q, previous)) < 0:
                            q = [-c for c in q]
                        quats.append(q)
                        previous = q
                    channel(node, 'rotation', builder.floats(quats, 'VEC4'), len(quats))
                is_root = not any(a in animated for a in ancestors(node, parent_of))
                if translations and (is_root or options.translations == 'all'):
                    values = [[c * meter for c in t] for t in translations]
                    channel(node, 'translation', builder.floats(values, 'VEC3'), len(values))

            for node, plan in morph_plan.items():
                count = len(gltf['meshes'][gltf['nodes'][node]['mesh']]['weights'])
                if action in plan:
                    first, frames = plan[action]
                    weights = []
                    for frame in range(frames):
                        row = [0.0] * count
                        row[first + frame] = 1.0
                        weights.extend(row)
                    channel(node, 'weights', builder.floats(weights, 'SCALAR'), frames)
                else:
                    channel(node, 'weights', builder.floats([0.0] * count * 2, 'SCALAR'), 2, 'STEP')

            if channels:
                animation = {'name': action, 'channels': channels, 'samplers': samplers}
                if action in actions_meta:
                    animation['extras'] = actions_meta[action]
                animations.append(animation)

        if morph_mismatch:
            warnings.append(f'morph skipped, vertex count differs from the DAE: {", ".join(sorted(morph_mismatch))}')
        if missing_parts:
            warnings.append(f'animated parts without a node: {", ".join(sorted(missing_parts))}')
        gltf['animations'] = animations
        gltf['scenes'][0]['extras'] = {'animationSet': adb.name, 'fps': options.fps}
        stats['animations'] = len(animations)
        stats['morph_targets'] = sum(len(m.get('weights', [])) for m in gltf.get('meshes', []))


def ancestors(node, parent_of):
    parent = parent_of.get(node)
    while parent is not None:
        yield parent
        parent = parent_of.get(parent)


def write_glb(path, gltf, binary):
    text = json.dumps(gltf, separators=(',', ':')).encode('utf-8')
    text += b' ' * (-len(text) % 4)
    binary += b'\0' * (-len(binary) % 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as stream:
        stream.write(struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(text) + 8 + len(binary)))
        stream.write(struct.pack('<I4s', len(text), b'JSON'))
        stream.write(text)
        stream.write(struct.pack('<I4s', len(binary), b'BIN\0'))
        stream.write(binary)


def collect(inputs):
    for item in inputs:
        if item.is_dir():
            yield from sorted(item.rglob('*.dae'))
        elif item.suffix.lower() == '.dae':
            yield item
        else:
            print(f'skip (not a .dae or folder): {item}', file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('inputs', nargs='*', type=Path, default=[DEFAULT_FIGURES], help='.dae files or folders (default: Assets/EvilIslands/Figures)')
    parser.add_argument('--out-dir', type=Path, help='write <name>.glb here instead of next to each .dae')
    parser.add_argument('--animation-root', type=Path, default=DEFAULT_ANIMATIONS, help='folder searched for <figure>.adb.yaml')
    parser.add_argument('--fps', type=float, default=25.0,
                        help='animation frame rate (default: 25, estimated from foot sliding against movement_speed in .adb)')
    parser.add_argument('--translations', choices=('root', 'all'), default='root',
                        help='which parts take translation keys: only the topmost animated part (default) or every part')
    parser.add_argument('--conjugate', action='store_true', help='invert the rotation keys (if limbs bend the wrong way)')
    parser.add_argument('--no-animations', action='store_true', help='geometry and hierarchy only')
    parser.add_argument('--no-morph', action='store_true', help='skip vertex animation (morph targets)')
    parser.add_argument('--morph-threshold', type=float, default=1e-3, help='ignore morph tracks whose largest offset is below this (metres)')
    parser.add_argument('--embed-textures', action='store_true', help='pack PNG files into the .glb')
    parser.add_argument('--no-flip-v', dest='flip_v', action='store_false', help='keep COLLADA texture V as is')
    parser.add_argument('--keep-z-up', action='store_true', help='do not add the Z-up to Y-up root rotation')
    parser.add_argument('--keep-empty', action='store_true', help='keep nodes without geometry or children (lights)')
    options = parser.parse_args()
    options.animation_root = options.animation_root.resolve() if options.animation_root else None

    converter = Converter(options)
    files = list(collect([p.resolve() for p in options.inputs]))
    failures = 0
    for dae_path in files:
        out_path = (options.out_dir.resolve() / f'{dae_path.stem}.glb') if options.out_dir else dae_path.with_suffix('.glb')
        try:
            stats, warnings = converter.convert(dae_path, out_path)
        except Exception as error:  # keep going through the batch
            failures += 1
            print(f'FAIL {dae_path.name}: {error!r}', file=sys.stderr)
            continue
        details = f'{stats["animations"]} animations' if stats['animations'] else 'static'
        if stats.get('morph_targets'):
            details += f', {stats["morph_targets"]} morph targets'
        print(f'ok   {dae_path.name} -> {out_path.name} ({details})')
        for warning in warnings:
            print(f'     warning: {warning}')
    print(f'{len(files) - failures}/{len(files)} converted')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
