#!/usr/bin/env python3
"""
scripts/design_surrogate_structures.py
(docstringは省略)
"""
import sys
import json
from pathlib import Path
import argparse
import numpy as np
from itertools import combinations, product, permutations
from collections import defaultdict
from typing import Dict, List, Tuple, Optional, Set, Any
from tqdm import tqdm
import random
import io
import traceback
import math 
import os 
from multiprocessing import Pool, cpu_count

# --- ASE (Atomic Simulation Environment) のインポート ---
try:
    from ase import Atoms
    from ase.build import bulk, surface, molecule, make_supercell, fcc111, bcc111, add_adsorbate, add_vacuum, stack
    from ase.spacegroup import crystal as ase_crystal
    from ase.io import read, write
    from ase.data import covalent_radii, atomic_numbers, reference_states 
    from ase.calculators.lj import LennardJones
    from ase.optimize import BFGS
    from ase.filters import ExpCellFilter
    from ase.lattice.cubic import BodyCenteredCubic, FaceCenteredCubic, SimpleCubic
    from ase.lattice.hexagonal import HexagonalClosedPacked
    try:
        from ase.build.supercells import make_supercell as ase_make_supercell 
        from ase.build import find_optimal_cell_shape 
    except ImportError:
        ase_make_supercell = make_supercell 
        find_optimal_cell_shape = None
except ImportError:
    print("Error: ASE is required for this script. Please install it (`pip install ase`).", file=sys.stderr)
    sys.exit(1)


# --- プロジェクトルートを解決し、sys.pathに追加 ---
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from hdnnp import config as hdnnp_config # [修正] configをインポート

# --- ANSIカラーコード ---
RESET = "\033[0m"
BOLD = "\033[1m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
CYAN = "\033[36m"

# log関数 (tqdm.write を使用)
def log(message, level="INFO", file_handle=None):
    colors = {"INFO": GREEN, "WARN": YELLOW, "ERROR": RED, "DEBUG": CYAN}
    
    # ▼▼▼ 修正箇所 ▼▼▼
    # DEBUG レベルのログは tqdm.write をスキップし、ファイルにのみ書き込む
    # (tqdm.write はコンソール出力のボトルネックになりやすいため)
    if level != "DEBUG":
        log_entry = f"{colors.get(level, RESET)}[{level}]{RESET} {message}"
        tqdm.write(log_entry, file=sys.stderr)
    # ▲▲▲ 修正箇所 ▲▲▲

    if file_handle:
        # ファイルには DEBUG を含む全てのレベルのログを書き込む
        plain_message = f"[{level}] {message}"
        file_handle.write(plain_message + '\n')

# --- ヘルパー関数 ---

def get_geometry_from_atoms(atoms: Atoms) -> Tuple[Dict[str, List[float]], Dict[str, List[float]]]:
    """構造内の原子間距離と結合角を計算する"""
    distances = defaultdict(list)
    angles = defaultdict(list)
    symbols = atoms.get_chemical_symbols()
    n_atoms = len(atoms)

    all_dists = atoms.get_all_distances(mic=True)
    for i, j in combinations(range(n_atoms), 2):
        pair_name = "-".join(sorted([symbols[i], symbols[j]]))
        distances[pair_name].append(all_dists[i, j])

    for j in range(n_atoms): 
        neighbors = [i for i in range(n_atoms) if i != j]
        if len(neighbors) < 2:
            continue
        neighbor_indices_with_dist = []
        for i in neighbors:
            dist_vec = atoms.positions[i] - atoms.positions[j]
            dist_vec -= atoms.cell.scaled_positions(dist_vec).round() @ atoms.cell
            neighbor_indices_with_dist.append((i, np.linalg.norm(dist_vec)))

        neighbor_indices_with_dist.sort(key=lambda x: x[1])
        nearby_neighbors = [idx for idx, dist in neighbor_indices_with_dist[:10]]

        if len(nearby_neighbors) < 2:
            continue

        for i_idx, k_idx in combinations(nearby_neighbors, 2):
            try:
                angle = atoms.get_angle(i_idx, j, k_idx, mic=True)
                center_species = symbols[j]
                neighbor_species = sorted([symbols[i_idx], symbols[k_idx]])
                triplet_name = f"{'-'.join(neighbor_species)}-({center_species})"
                angles[triplet_name].append(angle)
            except Exception as e_angle:
                continue 
    return distances, angles

# --- ▼▼▼ 修正版 (3): score_structure 関数 (ANGLE_WEIGHT を引数に追加) ▼▼▼ ---
def score_structure(atoms: Atoms, target_motifs: dict, structure_name: str, angle_weight: float) -> float:
    """
    与えられた構造がターゲットモチーフをどの程度再現しているかスコアリングする (動的 ANGLE_WEIGHT 適用版)
    - 対策1: LJポテンシャルエネルギーによるペナルティ
    - 対策2: スコアを原子数で正規化 (モチーフ密度を評価)
    - 修正3: 角度スコアに動的な重み (angle_weight) を乗算
    """
    if len(atoms) == 0:
        return 0.0

    # --- 既存の計算: 距離、角度 ---
    distances, angles = get_geometry_from_atoms(atoms)
    
    # --- 既存の計算: 近接ペナルティ ---
    min_dist_penalty = 0.0
    close_pairs_info = [] # デバッグ用

    all_dists = atoms.get_all_distances(mic=True)
    symbols = atoms.get_chemical_symbols()
    for i, j in combinations(range(len(atoms)), 2):
        # 共有結合半径の合計の85%より近い場合にペナルティ
        min_allowed_dist = (covalent_radii[atomic_numbers[symbols[i]]] + covalent_radii[atomic_numbers[symbols[j]]]) * 0.85
        if all_dists[i, j] < min_allowed_dist:
            penalty_value = 50 * (min_allowed_dist - all_dists[i, j])**2 # 距離差の二乗に比例したペナルティ
            min_dist_penalty += penalty_value

    # --- ★ モチーフの総スコアを計算 (距離と角度を分離) ---
    total_distance_score = 0.0
    total_angle_score = 0.0
    motifs_found_count = 0
    
    # ターゲット距離モチーフのマッチング
    target_distances = target_motifs.get("target_distances", [])
    
    for motif in target_distances: 
        pair = motif["pair"]
        pair_range = motif["range"]
        motif_score = motif["score"] # key_motifs.json由来のスコア

        count = sum(1 for d in distances.get(pair, []) if pair_range[0] <= d < pair_range[1])
        if count > 0:
            contribution = motif_score * count 
            total_distance_score += contribution # 距離スコアに加算
            motifs_found_count += 1

    # ターゲット角度モチーフのマッチング
    target_angles = target_motifs.get("target_angles", [])

    for motif in target_angles: 
        triplet = motif["triplet"]
        angle_range = motif["range"]
        motif_score = motif["score"] # key_motifs.json由来のスコア

        count = sum(1 for a in angles.get(triplet, []) if angle_range[0] <= a < angle_range[1])
        if count > 0:
            contribution = motif_score * count
            total_angle_score += contribution # 角度スコアに加算
            motifs_found_count += 1

    # --- ★ 修正点: ANGLE_WEIGHT の適用 ---
    total_motif_score = total_distance_score + (total_angle_score * angle_weight)
    
    # --- ★ 対策1: エネルギーペナルティの計算 (変更なし) ---
    energy_penalty = 0.0
    energy_per_atom = 0.0
    try:
        final_lj_energy = atoms.get_potential_energy()
        energy_per_atom = final_lj_energy / len(atoms)
        energy_penalty = max(0, energy_per_atom) * 50.0 
    except Exception as e_get_energy:
        pass 

    # --- ★ 対策2: スコアの正規化と最終スコアの計算 (変更なし) ---
    
    # モチーフスコアを原子数で正規化
    score_per_atom = total_motif_score / len(atoms)
    
    # 最終スコア = (正規化モチーフスコア) - (近接ペナルティ) - (エネルギーペナルティ)
    final_score = score_per_atom - min_dist_penalty - energy_penalty

    return final_score
# --- ▲▲▲ 修正版の score_structure 関数ここまで ▲▲▲ ---

def get_covalent_radius(symbol: str) -> float:
    """元素記号に対応する共有結合半径を返す（見つからない場合はデフォルト値）"""
    try: return covalent_radii[atomic_numbers[symbol]]
    except (KeyError, IndexError): return 1.2 # Default radius if not found

def build_cluster_from_motifs(top_motifs: List[Dict], box_size: float = 20.0, max_atoms: int = 50) -> Tuple[Atoms, str]:
    """(関数内容は変更なし、コメント省略)"""
    log("Building cluster directly from top motifs...", level="INFO")
    if not top_motifs: raise ValueError("Top motifs list is empty.")

    atoms = Atoms(cell=[box_size, box_size, box_size], pbc=True)
    name_parts = []
    added_motif_identifiers = set() 

    initial_motif = top_motifs[0]
    motif_id = f"{initial_motif['type']}_{initial_motif.get('pair', initial_motif.get('triplet'))}_{initial_motif['range'][0]:.2f}_{initial_motif['range'][1]:.2f}"
    if initial_motif['type'] == 'distance':
        pair = initial_motif["pair"]; dist = np.mean(initial_motif["range"]); el1, el2 = pair.split('-')
        atoms.extend(Atoms([el1, el2], positions=[(0, 0, 0), (dist, 0, 0)])); name_parts.append(f"{pair}_d{dist:.2f}")
        added_motif_identifiers.add(motif_id)
    elif initial_motif['type'] == 'angle':
        triplet_str = initial_motif["triplet"]; angle_deg = np.mean(initial_motif["range"]); angle_rad = np.deg2rad(angle_deg)
        parts = triplet_str.replace('(', '').replace(')', '').split('-'); center_el = parts[-1]; neighbor_els = sorted(parts[:-1])
        d = np.mean([get_covalent_radius(s) for s in [center_el] + neighbor_els]) * 2.0
        pos1 = [d, 0, 0]; pos2 = [d * np.cos(angle_rad), d * np.sin(angle_rad), 0]
        atoms.extend(Atoms([neighbor_els[0], center_el, neighbor_els[1]], positions=[pos1, (0, 0, 0), pos2])); name_parts.append(f"{triplet_str}_a{angle_deg:.1f}")
        added_motif_identifiers.add(motif_id)
    atoms.center(about=(box_size/2, box_size/2, box_size/2)) 

    num_placement_attempts = 100 
    added_count = 0
    for motif in top_motifs[1:]:
        if len(atoms) >= max_atoms: break 
        motif_id = f"{motif['type']}_{motif.get('pair', motif.get('triplet'))}_{motif['range'][0]:.2f}_{motif['range'][1]:.2f}"
        if motif_id in added_motif_identifiers: continue 

        added_this_motif = False
        for _ in range(num_placement_attempts):
            if not len(atoms): continue
            anchor_idx = np.random.randint(len(atoms)); anchor_symbol = atoms.get_chemical_symbols()[anchor_idx]
            anchor_pos = atoms.positions[anchor_idx]
            pos_to_add, new_atom_symbol = None, None

            try:
                if motif['type'] == 'distance':
                    pair_elements = motif['pair'].split('-'); target_dist = np.mean(motif['range'])
                    if anchor_symbol == pair_elements[0]: new_atom_symbol = pair_elements[1]
                    elif anchor_symbol == pair_elements[1]: new_atom_symbol = pair_elements[0]
                    else: continue 
                    rand_vec = np.random.randn(3); norm = np.linalg.norm(rand_vec)
                    if norm < 1e-6: continue
                    rand_vec /= norm
                    pos_to_add = anchor_pos + rand_vec * target_dist

                elif motif['type'] == 'angle':
                    triplet_parts = motif['triplet'].replace('(', '').replace(')', '').split('-'); center_el = triplet_parts[-1]; neighbor_els = sorted(triplet_parts[:-1])
                    target_angle_rad = np.deg2rad(np.mean(motif['range']))

                    if anchor_symbol != center_el: continue 

                    potential_neighbors = []
                    current_symbols = atoms.get_chemical_symbols()
                    for i in range(len(atoms)):
                        if i == anchor_idx: continue
                        dist_vec = atoms.positions[i] - anchor_pos
                        dist_vec -= atoms.cell.scaled_positions(dist_vec).round() @ atoms.cell # MIC
                        cutoff_dist = (get_covalent_radius(anchor_symbol) + get_covalent_radius(current_symbols[i])) * 1.5 
                        if np.linalg.norm(dist_vec) < cutoff_dist and current_symbols[i] in neighbor_els:
                             potential_neighbors.append(i)

                    if not potential_neighbors: continue 
                    neighbor_idx = random.choice(potential_neighbors); neighbor_symbol = current_symbols[neighbor_idx]
                    new_atom_symbol = next((s for s in neighbor_els if s != neighbor_symbol), neighbor_els[0])

                    v1 = atoms.positions[neighbor_idx] - anchor_pos 
                    v1 -= atoms.cell.scaled_positions(v1).round() @ atoms.cell # MIC
                    norm_v1 = np.linalg.norm(v1)
                    if norm_v1 < 1e-6: continue

                    v_perp = np.random.randn(3)
                    v_perp -= v_perp.dot(v1 / norm_v1) * (v1 / norm_v1) 
                    norm_v_perp = np.linalg.norm(v_perp)
                    if norm_v_perp < 1e-6: continue
                    v_perp /= norm_v_perp

                    target_dist_new = (get_covalent_radius(anchor_symbol) + get_covalent_radius(new_atom_symbol)) 
                    v_new_dir = (v1 / norm_v1) * np.cos(target_angle_rad) + v_perp * np.sin(target_angle_rad)
                    v_new = target_dist_new * v_new_dir
                    pos_to_add = anchor_pos + v_new

            except Exception as e_pos:
                 log(f"DEBUG: Error calculating position for motif {motif_id}: {e_pos}", level="DEBUG")
                 continue

            if pos_to_add is not None and new_atom_symbol is not None:
                too_close = False; min_dist_allowed_factor = 0.80
                for existing_idx, existing_pos in enumerate(atoms.positions):
                    dist_vec = pos_to_add - existing_pos
                    dist_vec -= atoms.cell.scaled_positions(dist_vec).round() @ atoms.cell # MIC
                    dist_sq = np.dot(dist_vec, dist_vec)
                    min_r1 = get_covalent_radius(new_atom_symbol); min_r2 = get_covalent_radius(atoms.get_chemical_symbols()[existing_idx])
                    min_dist_allowed = (min_r1 + min_r2) * min_dist_allowed_factor
                    if dist_sq < min_dist_allowed**2:
                        too_close = True; break
                if not too_close:
                    atoms.append(new_atom_symbol); atoms.positions[-1] = pos_to_add % np.diag(atoms.cell) 
                    added_this_motif = True; break 
        if added_this_motif:
            name_parts.append(motif.get('pair', motif.get('triplet')).replace('(','').replace(')',''))
            added_motif_identifiers.add(motif_id); added_count += 1

    log(f"Added {added_count} unique motifs to the initial cluster. Total atoms: {len(atoms)}", level="INFO")
    unique_name_parts = []; seen_parts = set()
    for part in name_parts:
        if part not in seen_parts: unique_name_parts.append(part); seen_parts.add(part)
    name = "cluster_from_" + "_".join(unique_name_parts[:4]) 

    if len(atoms) > 1:
        try:
            atoms.calc = LennardJones()
            opt = BFGS(atoms, logfile=None)
            opt.run(fmax=1.0, steps=10)
        except Exception as e_lj_cluster:
            log(f"WARN: LJ pre-relaxation failed for cluster {name}: {e_lj_cluster}", level="WARN")

    return atoms, name


# === 構造生成関数 ===

# [修正] configから刻み数を読み込む
lattice_steps = hdnnp_config.SURROGATE_DESIGN_LATTICE_STEPS
ca_ratio_steps = hdnnp_config.SURROGATE_DESIGN_CA_RATIO_STEPS

def generate_elemental_candidates(species_list: List[str]):
    """1) 元素金属・単体の代表相"""
    crystal_structures = ['fcc', 'bcc', 'hcp', 'sc', 'diamond']
    elemental_phases = {}
    crystal_structures_to_try = set(crystal_structures) 

    for el in species_list:
        try:
            num = atomic_numbers[el]
            if num in reference_states:
                ref = reference_states[num]
                if ref and ref.get('symmetry'):
                    phase_name = ref['symmetry'].lower()
                    elemental_phases[el] = phase_name
                    if phase_name in ['graphite', 'a7', 'a10']: 
                        crystal_structures_to_try.add(phase_name)
            else:
                ref = None
        except KeyError:
             log(f"DEBUG: Element '{el}' not found in ase.data.atomic_numbers or reference_states.", level="DEBUG")
             continue 

    # [修正] 格子定数の範囲と刻み数をconfigから使用
    lattice_constants = np.linspace(2.5, 6.0, lattice_steps)
    log("Generating 1-component candidates (Elemental Phases)...", level="DEBUG")

    for crystal_structure_name, element, a in product(crystal_structures_to_try, species_list, lattice_constants):
        try:
            atoms = None
            name_suffix = f"{element}_{crystal_structure_name}_a{a:.2f}"
            log(f"DEBUG: Trying elemental: {name_suffix}", level="DEBUG")
            if crystal_structure_name == 'hcp':
                # [修正] c/a比の範囲と刻み数をconfigから使用
                for ca_ratio in np.linspace(1.58, 1.81, ca_ratio_steps): 
                    try:
                        atoms = bulk(element, 'hcp', a=a, c=a*ca_ratio)
                        hcp_name = f"{element}_hcp_a{a:.2f}_ca{ca_ratio:.3f}"
                        if atoms:
                            yield atoms, hcp_name
                            log(f"DEBUG: Successfully generated elemental: {hcp_name}", level="DEBUG")
                    except Exception as e_hcp:
                         log(f"WARN: Failed generating hcp {element} a={a:.2f}, ca={ca_ratio:.3f}: {e_hcp}", level="WARN")
            elif crystal_structure_name == 'a7':
                 try:
                    atoms = ase_crystal('As', basis=[(0.226, 0.226, 0.226)], spacegroup=166,
                                    cellpar=[4.13, 4.13, 4.13, 58.0, 58.0, 58.0])
                    atoms.set_chemical_symbols([element] * len(atoms))
                    atoms.set_cell(atoms.cell * (a/4.13), scale_atoms=True)
                    a7_name = f"{element}_A7_scaled_a{a:.2f}"
                    yield atoms, a7_name
                    log(f"DEBUG: Successfully generated elemental A7: {a7_name}", level="DEBUG")
                 except Exception as e_a7:
                    log(f"WARN: Failed generating A7 {element} scaled_a={a:.2f}: {e_a7}\n{traceback.format_exc()}", level="WARN")
            elif crystal_structure_name == 'a10': 
                try:
                    # [修正] c/a比の刻みを使用
                    ca_ratio_a10 = np.linspace(0.5, 0.7, ca_ratio_steps)[len(np.linspace(0.5, 0.7, ca_ratio_steps))//2] # 中間的な値
                    atoms = ase_crystal(element, basis=[(0, 0.75, 0.125)], spacegroup=141, 
                                    cellpar=[a, a, a*ca_ratio_a10, 90, 90, 90]) 
                    a10_name = f"{element}_A10_a{a:.2f}"
                    yield atoms, a10_name
                    log(f"DEBUG: Successfully generated elemental A10: {a10_name}", level="DEBUG")
                except Exception as e_a10:
                    log(f"WARN: Failed generating A10 {element} a={a:.2f}: {e_a10}\n{traceback.format_exc()}", level="WARN")
            else: 
                is_cubic_structure = crystal_structure_name in ['fcc','bcc','sc','diamond']
                atoms = bulk(element, crystalstructure=crystal_structure_name, a=a, cubic=is_cubic_structure)
                if atoms:
                    yield atoms, name_suffix
                    log(f"DEBUG: Successfully generated elemental: {name_suffix}", level="DEBUG")
        except Exception as e:
            log(f"WARN: Failed generating elemental {element} {crystal_structure_name} a={a:.2f}: {e}\n{traceback.format_exc()}", level="WARN")
            continue

def generate_simple_prototype_candidates(species_list: List[str]):
    """2) 単純原型構造 (二元系中心)"""
    # [修正] 格子定数の範囲と刻み数をconfigから使用
    lattice_constants = np.linspace(3.0, 7.0, lattice_steps)
    log("Generating 2-component candidates (Simple Prototypes)...", level="DEBUG")
    if len(species_list) < 2: return

    prototypes_11 = {'rocksalt': True, 'cscl': True, 'zincblende': True, 'wurtzite': False}
    crystal_code_nias = 'B81' 
    crystal_code_rutile = 'C4' 
    crystal_code_corundum = 'D51' 

    for (el1, el2), a in product(combinations(species_list, 2), lattice_constants):
        for crystal_name, is_cubic in prototypes_11.items():
            try:
                atoms = None
                formula = f'{el1}{el2}'
                name_suffix = f"{formula}_{crystal_name}_a{a:.2f}"
                log(f"DEBUG: Trying prototype 1:1 ({crystal_name}): {name_suffix}", level="DEBUG")

                if crystal_name == 'wurtzite':
                    # [修正] c/a比の刻みを使用
                    ideal_ca_ratio = np.linspace(1.6, 1.7, ca_ratio_steps)[len(np.linspace(1.6, 1.7, ca_ratio_steps))//2] 
                    atoms = bulk(formula, crystalstructure=crystal_name, a=a, c=a*ideal_ca_ratio)
                else:
                    atoms = bulk(formula, crystalstructure=crystal_name, a=a, cubic=is_cubic)

                if atoms:
                    yield atoms, name_suffix
                    log(f"DEBUG: Successfully generated prototype: {name_suffix}", level="DEBUG")
                    if crystal_name != 'cscl':
                         atoms_rev = atoms.copy()
                         atoms_rev.set_chemical_symbols([el2 if s==el1 else el1 for s in atoms.get_chemical_symbols()])
                         name_rev = f"{el2}{el1}_{crystal_name}_a{a:.2f}"
                         log(f"DEBUG: Trying prototype 1:1 ({crystal_name}) (reversed): {name_rev}", level="DEBUG")
                         yield atoms_rev, name_rev
                         log(f"DEBUG: Successfully generated prototype: {name_rev}", level="DEBUG")
            except ValueError as ve:
                 if f"Unknown structure: {crystal_name}" in str(ve):
                     log(f"DEBUG: bulk does not recognize '{crystal_name}' for {formula}. Skipping.", level="DEBUG")
                 else:
                     log(f"WARN: Failed generating prototype {formula} {crystal_name} a={a:.2f}: {ve}\n{traceback.format_exc()}", level="WARN")
            except Exception as e:
                log(f"WARN: Failed generating prototype {formula} {crystal_name} a={a:.2f}: {e}\n{traceback.format_exc()}", level="WARN")
            continue 

        crystal_name_orig = 'NiAs'
        try:
            # [修正] c/a比の刻みを使用
            for ca_ratio_nias in np.linspace(1.2, 1.4, ca_ratio_steps):
                name_suffix = f"{el1}{el2}_{crystal_code_nias}_a{a:.2f}_ca{ca_ratio_nias:.2f}"
                log(f"DEBUG: Trying prototype 1:1 ({crystal_name_orig} via ase_crystal): {name_suffix}", level="DEBUG")
                atoms = ase_crystal([el1, el2], 
                                    basis=[(0, 0, 0), (1/3, 2/3, 1/4)], 
                                    spacegroup=194, 
                                    cellpar=[a, a, a * ca_ratio_nias, 90, 90, 120],
                                    onduplicates='warn') 
                if len(atoms) == 4: atoms.set_chemical_symbols([el1, el1, el2, el2]) 
                elif len(atoms) == 2: atoms.set_chemical_symbols([el1, el2]) 
                else: atoms = None 

                if atoms:
                    yield atoms, name_suffix
                    log(f"DEBUG: Successfully generated prototype: {name_suffix}", level="DEBUG")
                    name_rev = f"{el2}{el1}_{crystal_code_nias}_a{a:.2f}_ca{ca_ratio_nias:.2f}"
                    log(f"DEBUG: Trying prototype 1:1 ({crystal_name_orig} via ase_crystal) (reversed): {name_rev}", level="DEBUG")
                    atoms_rev = atoms.copy()
                    if len(atoms_rev)==4: atoms_rev.set_chemical_symbols([el2, el2, el1, el1])
                    elif len(atoms_rev)==2: atoms_rev.set_chemical_symbols([el2, el1])
                    yield atoms_rev, name_rev
                    log(f"DEBUG: Successfully generated prototype: {name_rev}", level="DEBUG")
        except Exception as e:
            log(f"WARN: Failed generating prototype {crystal_code_nias} ({crystal_name_orig}) {el1}{el2} a={a:.2f} via ase_crystal: {e}\n{traceback.format_exc()}", level="WARN")

        prototypes_12 = ['fluorite'] 

        for crystal_name in prototypes_12:
            try:
                stoich = f'{el1}{el2}2'
                name_suffix = f"{stoich}_{crystal_name}_a{a:.2f}"
                log(f"DEBUG: Trying prototype 1:2 ({crystal_name}): {name_suffix}", level="DEBUG")
                atoms = bulk(stoich, crystalstructure=crystal_name, a=a, cubic=True)
                if atoms:
                    yield atoms, name_suffix
                    log(f"DEBUG: Successfully generated prototype: {name_suffix}", level="DEBUG")

                stoich_rev = f'{el2}{el1}2' 
                name_suffix_rev = f"{stoich_rev}_{crystal_name}_a{a:.2f}"
                log(f"DEBUG: Trying prototype 2:1 (Anti-{crystal_name}): {name_suffix_rev}", level="DEBUG")
                atoms_rev = bulk(stoich_rev, crystalstructure=crystal_name, a=a, cubic=True)
                if atoms_rev:
                    yield atoms_rev, name_suffix_rev
                    log(f"DEBUG: Successfully generated prototype: {name_suffix_rev}", level="DEBUG")
            except ValueError as ve:
                 if f"Unknown structure: {crystal_name}" in str(ve):
                     log(f"DEBUG: bulk does not recognize '{crystal_name}'. Skipping.", level="DEBUG")
                 else:
                     log(f"WARN: Failed generating prototype {crystal_name} {el1}{el2}2/{el2}{el1}2 a={a:.2f}: {ve}\n{traceback.format_exc()}", level="WARN")
            except Exception as e:
                log(f"WARN: Failed generating prototype {crystal_name} {el1}{el2}2/{el2}{el1}2 a={a:.2f}: {e}\n{traceback.format_exc()}", level="WARN")
            continue 

        crystal_name_orig = 'Rutile'
        try:
            # [修正] c/a比の刻みを使用
            for ca_ratio_rutile in np.linspace(0.6, 0.7, ca_ratio_steps):
                rutile_x = 0.305 

                stoich = f'{el1}{el2}2'
                name_suffix = f"{stoich}_{crystal_code_rutile}_a{a:.2f}_ca{ca_ratio_rutile:.2f}"
                log(f"DEBUG: Trying prototype 1:2 ({crystal_name_orig} via ase_crystal): {name_suffix}", level="DEBUG")
                atoms = ase_crystal([el1, el2], 
                                    basis=[(0, 0, 0), (rutile_x, rutile_x, 0)], 
                                    spacegroup=136, 
                                    cellpar=[a, a, a * ca_ratio_rutile, 90, 90, 90],
                                    onduplicates='warn')
                if len(atoms) == 6:
                    symbols_ordered = [''] * 6
                    pos = atoms.get_scaled_positions()
                    site_2a_found = 0
                    site_4f_found = 0
                    for i in range(6):
                        if np.allclose(pos[i], [0,0,0], atol=0.01) or np.allclose(pos[i], [0.5,0.5,0.5], atol=0.01):
                            symbols_ordered[i] = el1; site_2a_found += 1
                        elif np.isclose(pos[i][2], 0, atol=0.01) or np.isclose(pos[i][2], 0.5, atol=0.01):
                            symbols_ordered[i] = el2; site_4f_found += 1
                    if site_2a_found == 2 and site_4f_found == 4 and all(symbols_ordered):
                         atoms.set_chemical_symbols(symbols_ordered)
                    else: atoms.set_chemical_symbols([el1]*2 + [el2]*4) 
                else: atoms = None 

                if atoms:
                    yield atoms, name_suffix
                    log(f"DEBUG: Successfully generated prototype: {name_suffix}", level="DEBUG")

                stoich_rev = f'{el2}{el1}2'
                name_suffix_rev = f"{stoich_rev}_{crystal_code_rutile}_a{a:.2f}_ca{ca_ratio_rutile:.2f}"
                log(f"DEBUG: Trying prototype 2:1 (Anti-{crystal_name_orig} via ase_crystal): {name_suffix_rev}", level="DEBUG")
                if atoms: 
                    atoms_rev = atoms.copy()
                    symbols_rev_ordered = [el2 if s == el1 else el1 for s in atoms.get_chemical_symbols()]
                    atoms_rev.set_chemical_symbols(symbols_rev_ordered)
                    yield atoms_rev, name_suffix_rev
                    log(f"DEBUG: Successfully generated prototype: {name_suffix_rev}", level="DEBUG")

        except Exception as e:
            log(f"WARN: Failed generating prototype {crystal_code_rutile} ({crystal_name_orig}) {el1}{el2}2/{el2}{el1}2 a={a:.2f} via ase_crystal: {e}\n{traceback.format_exc()}", level="WARN")


        crystal_name_orig = 'Corundum'
        try:
             # [修正] c/a比の刻みを使用
             for ca_ratio_corundum in np.linspace(2.6, 2.8, ca_ratio_steps):
                 stoich = f'{el1}2{el2}3'
                 name_suffix = f"{stoich}_{crystal_code_corundum}_a{a:.2f}_ca{ca_ratio_corundum:.2f}"
                 log(f"DEBUG: Trying prototype 2:3 ({crystal_name_orig} via ase_crystal): {name_suffix}", level="DEBUG")
                 basis_atoms = [(0, 0, 0.352), 
                                (0.306, 0, 0.25)] 
                 atoms = ase_crystal([el1, el2], 
                                    basis=basis_atoms,
                                    spacegroup=167, 
                                    cellpar=[a, a, a * ca_ratio_corundum, 90, 90, 120], 
                                    onduplicates='warn')

                 if len(atoms) == 30: atoms.set_chemical_symbols([el1]*12 + [el2]*18)
                 else: atoms = None 

                 if atoms:
                     yield atoms, name_suffix
                     log(f"DEBUG: Successfully generated prototype: {name_suffix}", level="DEBUG")

        except Exception as e:
             log(f"WARN: Failed generating prototype {crystal_code_corundum} ({crystal_name_orig}) {el1}2{el2}3 a={a:.2f} via ase_crystal: {e}\n{traceback.format_exc()}", level="WARN")
             pass 

def generate_intermetallic_candidates(species_list: List[str]):
    """3) 金属間化合物の規則相・ホイスラー群 (ASEバージョン依存回避のため L10/L12 を ase_crystal で定義)"""
    # [修正] 格子定数の範囲と刻み数をconfigから使用
    lattice_constants = np.linspace(3.5, 6.5, lattice_steps)
    log("Generating candidates (Intermetallics, Heuslers)...", level="DEBUG")

    if len(species_list) >= 2:
        for (el1, el2), a in product(combinations(species_list, 2), lattice_constants):
            
            # --- ▼▼▼ 修正: L10 (AuCu) を ase_crystal で定義 ▼▼▼
            # P4/mmm (No. 123), el1 at (0,0,0), el2 at (0.5, 0.5, 0.5) (c=a と仮定)
            try:
                name = f"{el1}{el2}_L10_a{a:.2f}"
                log(f"DEBUG: Trying L10 (manual, P4/mmm): {name}", level="DEBUG")
                atoms = ase_crystal(
                    [el1, el2],
                    basis=[(0, 0, 0), (0.5, 0.5, 0.5)],
                    spacegroup=123, 
                    cellpar=[a, a, a, 90, 90, 90], # c=a (cubic-like)
                    onduplicates='warn', primitive_cell=False
                )
                if atoms and len(atoms) == 2:
                    atoms.set_chemical_symbols([el1, el2])
                    yield atoms, name
                    log(f"DEBUG: Successfully generated L10 (manual): {name}", level="DEBUG")
            except Exception as e: 
                log(f"WARN: Failed generating L10 (manual) {el1}{el2} a={a:.2f}: {e}\n{traceback.format_exc()}", level="WARN")
            # --- ▲▲▲ 修正ここまで ▲▲▲

            # --- ▼▼▼ 修正: L12 (AuCu3) を ase_crystal で定義 ▼▼▼
            # Pm-3m (No. 221), A(1a) at (0,0,0), B(3c) at (0.5, 0.5, 0)
            try:
                name = f"{el1}3{el2}_L12_a{a:.2f}"
                log(f"DEBUG: Trying L12 A3B (manual, Pm-3m): {name}", level="DEBUG")
                atoms1 = ase_crystal(
                    [el1, el2], # 1つの方(el1)を 1a サイトに、3つの方(el2)を 3c サイトに
                    basis=[(0, 0, 0), (0.5, 0.5, 0)], # A(1a) と B(3c) のサイトを定義
                    spacegroup=221,
                    cellpar=[a, a, a, 90, 90, 90],
                    primitive_cell=False, onduplicates='warn'
                )
                if atoms1 and len(atoms1) == 4: # (A:1, B:3)
                    atoms1.set_chemical_symbols([el1] * 1 + [el2] * 3)
                    yield atoms1, name
                    log(f"DEBUG: Successfully generated L12 A3B (manual): {name}", level="DEBUG")
            except Exception as e: 
                log(f"WARN: Failed generating L12 (manual) {el1}3{el2} a={a:.2f}: {e}\n{traceback.format_exc()}", level="WARN")

            try:
                name = f"{el2}3{el1}_L12_a{a:.2f}"
                log(f"DEBUG: Trying L12 B3A (manual, Pm-3m): {name}", level="DEBUG")
                atoms2 = ase_crystal(
                    [el2, el1], # 順番を入れ替え
                    basis=[(0, 0, 0), (0.5, 0.5, 0)], # B(1a) と A(3c) のサイトを定義
                    spacegroup=221,
                    cellpar=[a, a, a, 90, 90, 90],
                    primitive_cell=False, onduplicates='warn'
                )
                if atoms2 and len(atoms2) == 4: # (B:1, A:3)
                    atoms2.set_chemical_symbols([el2] * 1 + [el1] * 3)
                    yield atoms2, name
                    log(f"DEBUG: Successfully generated L12 B3A (manual): {name}", level="DEBUG")
            except Exception as e: 
                log(f"WARN: Failed generating L12 (manual) {el2}3{el1} a={a:.2f}: {e}\n{traceback.format_exc()}", level="WARN")
            # --- ▲▲▲ 修正ここまで ▲▲▲


    if len(species_list) >= 3:
        # ( ... Heusler / C1b の部分は変更なし ...)
        log(f"DEBUG: Generating Heusler candidates for {species_list}...", level="DEBUG") 
        heusler_lattice_constants = np.linspace(4.5, 6.5, lattice_steps) 
        for (elX, elY, elZ), a in product(permutations(species_list, 3), heusler_lattice_constants):
            try:
                formula_l21 = f'{elX}2{elY}{elZ}'
                name = f"{formula_l21}_L21_Heusler_a{a:.2f}"
                log(f"DEBUG: Trying L21 (Full Heusler): {name}", level="DEBUG")
                atoms = ase_crystal(
                    [elX, elY, elZ],
                    basis=[(0.25, 0.25, 0.25), (0, 0, 0), (0.5, 0.5, 0.5)],
                    spacegroup=225, # Fm-3m
                    cellpar=[a, a, a, 90, 90, 90],
                    onduplicates='warn', primitive_cell=False
                )
                if atoms and len(atoms) == 16: 
                    atoms.set_chemical_symbols([elX]*8 + [elY]*4 + [elZ]*4)
                    yield atoms, name
                    log(f"DEBUG: Successfully generated L21 Heusler: {name}", level="DEBUG")
            except Exception as e_l21:
                log(f"WARN: Failed L21 Heusler {formula_l21} a={a:.2f}: {e_l21}", level="WARN")

    if len(species_list) >= 3:
        lattice_constants_c1b = np.linspace(3.5, 6.5, lattice_steps) 
        for (el1, el2, el3), a in product(permutations(species_list, 3), lattice_constants_c1b):
            try:
                formula_c1b = f'{el1}{el2}{el3}'
                name = f"{formula_c1b}_C1b_HalfHeusler_a{a:.2f}"
                log(f"DEBUG: Trying C1b (Half Heusler): {name}", level="DEBUG")
                atoms = ase_crystal(
                    [el1, el2, el3],
                    basis=[(0, 0, 0), (0.25, 0.25, 0.25), (0.5, 0.5, 0.5)], 
                    spacegroup=216, # F-43m
                    cellpar=[a, a, a, 90, 90, 90],
                    onduplicates='warn', primitive_cell=False
                )
                if atoms and len(atoms) == 12: 
                    atoms.set_chemical_symbols([el1]*4 + [el2]*4 + [el3]*4) 
                    yield atoms, name
                    log(f"DEBUG: Successfully generated C1b HalfHeusler: {name}", level="DEBUG")
            except Exception as e_c1b:
                log(f"WARN: Failed C1b HalfHeusler {formula_c1b} a={a:.2f}: {e_c1b}", level="WARN")
                
def generate_specific_ternary_phases(species_list: List[str]):
    """13) 特定の既知の三元秩序相 (Al3FePt5, AlFePt2 など) (ASEバージョン依存回避)"""
    required_elements = {"Al", "Fe", "Pt"}
    if not required_elements.issubset(set(species_list)):
        log("DEBUG: Skipping specific ternary phases, required elements (Al, Fe, Pt) not all present in species_list.", level="DEBUG")
        return

    # [修正] 格子定数の範囲と刻み数をconfigから使用
    lattice_constants = np.linspace(3.8, 4.2, lattice_steps) 
    lattice_constants_hex = np.linspace(4.5, 5.5, lattice_steps) 

    for a in lattice_constants:
        try:
            name = f"Al3FePt5_L12derived_Pm3m_a{a:.2f}"
            log(f"DEBUG: Trying specific ternary (L12-base): {name}", level="DEBUG")
            
            # --- ▼▼▼ 修正: bulk('L12') を ase_crystal(Pm-3m) に置換 ▼▼▼
            atoms = ase_crystal(
                ['Al', 'Pt'], # Al(1a), Pt(3c)
                basis=[(0, 0, 0), (0.5, 0.5, 0)],
                spacegroup=221,
                cellpar=[a, a, a, 90, 90, 90],
                primitive_cell=False, onduplicates='warn'
            )
            if atoms and len(atoms) == 4:
                 atoms.set_chemical_symbols(['Al'] * 1 + ['Pt'] * 3) # AlPt3
            # --- ▲▲▲ 修正ここまで ▲▲▲

            if atoms and len(atoms) == 4:
                 pt_indices = [i for i, sym in enumerate(atoms.symbols) if sym == 'Pt']
                 if pt_indices:
                     atoms[pt_indices[0]].symbol = 'Fe'
                     name_alfept2 = f"AlFePt2_L12derived_Pm3m_a{a:.2f}"
                     log(f"DEBUG: Generated L12-derived AlFePt2 instead: {name_alfept2}", level="DEBUG")
                     yield atoms, name_alfept2

            atoms_pm3m = ase_crystal(
                ['Pt', 'Fe', 'Al', 'Pt'],
                basis=[(0, 0, 0),             
                       (0.5, 0.5, 0.5),       
                       (0, 0.5, 0.5),         
                       (0.5, 0, 0)],          
                spacegroup=221,
                cellpar=[a, a, a, 90, 90, 90],
                onduplicates='warn', primitive_cell=False,
            )
            if atoms_pm3m and len(atoms_pm3m) == 8:
                 symbols_final = []
                 scaled_pos = atoms_pm3m.get_scaled_positions()
                 for p in scaled_pos:
                     is_1a = np.allclose(p, [0,0,0], atol=1e-3)
                     is_1b = np.allclose(p, [0.5,0.5,0.5], atol=1e-3)
                     is_3c = (np.isclose(p[0], 0) and np.isclose(p[1], 0.5) and np.isclose(p[2], 0.5)) or \
                             (np.isclose(p[0], 0.5) and np.isclose(p[1], 0) and np.isclose(p[2], 0.5)) or \
                             (np.isclose(p[0], 0.5) and np.isclose(p[1], 0.5) and np.isclose(p[2], 0))
                     is_3d = (np.isclose(p[0], 0.5) and np.isclose(p[1], 0) and np.isclose(p[2], 0)) or \
                             (np.isclose(p[0], 0) and np.isclose(p[1], 0.5) and np.isclose(p[2], 0)) or \
                             (np.isclose(p[0], 0) and np.isclose(p[1], 0) and np.isclose(p[2], 0.5))

                     if is_1a: symbols_final.append('Pt')
                     elif is_1b: symbols_final.append('Fe')
                     elif is_3c: symbols_final.append('Al')
                     elif is_3d: symbols_final.append('Pt')
                     else: symbols_final.append('?') 

                 if symbols_final.count('?') == 0 and \
                    symbols_final.count('Pt') == 4 and \
                    symbols_final.count('Fe') == 1 and \
                    symbols_final.count('Al') == 3:
                     atoms_pm3m.set_chemical_symbols(symbols_final)
                     name_pm3m = f"Al3FePt4_Pm3m_a{a:.2f}"
                     log(f"DEBUG: Successfully generated specific ternary: {name_pm3m}", level="DEBUG")
                     yield atoms_pm3m, name_pm3m
                 else:
                     log(f"WARN: Symbol assignment failed for Pm-3m structure a={a:.2f}", level="WARN")

        except Exception as e_l12d:
            log(f"WARN: Failed generating L12-derived ternary a={a:.2f}: {e_l12d}", level="WARN")

    # ( ... C14 派生のコードは変更なし ...)
    z_4f = 0.0625 
    x_6h = 0.8333 
    ideal_ca_ratio_c14 = np.linspace(1.6, 1.7, ca_ratio_steps)[len(np.linspace(1.6, 1.7, ca_ratio_steps))//2]

    for a in lattice_constants_hex:
        c = a * ideal_ca_ratio_c14 
        try:
            name = f"AlFePt2_C14derived_P63mmc_a{a:.2f}_c{c:.2f}"
            log(f"DEBUG: Trying specific ternary: {name}", level="DEBUG")
            atoms = ase_crystal(
                ['Al', 'Fe', 'Pt'], 
                basis=[(1/3, 2/3, z_4f), 
                       (0, 0, 0),        
                       (x_6h, 2*x_6h, 1/4)], 
                spacegroup=194,
                cellpar=[a, a, c, 90, 90, 120],
                onduplicates='warn', primitive_cell=False
            )
            if atoms and len(atoms) == 12:
                 atoms_c14_base = ase_crystal(
                     ['Mg', 'Zn', 'Zn'], # C14 (MgZn2)
                     basis=[(1/3, 2/3, 0.062), (0.833, 0.667, 0.25), (0,0,0)],
                     spacegroup=194, cellpar=[a, a, c, 90, 90, 120],
                     onduplicates='warn', primitive_cell=False
                 )
                 if atoms_c14_base and len(atoms_c14_base) == 12:
                     atoms_c14_base.set_chemical_symbols(['Mg']*4 + ['Zn']*8)
                 
                     mg_indices = [i for i, sym in enumerate(atoms_c14_base.symbols) if sym == 'Mg'] # 4 atoms
                     zn_indices = [i for i, sym in enumerate(atoms_c14_base.symbols) if sym == 'Zn'] # 8 atoms
                     if len(mg_indices)==4 and len(zn_indices)==8:
                         atoms_c14_base.symbols[mg_indices] = 'Al' 
                         zn_indices_for_fe = zn_indices[:2]
                         zn_indices_for_pt = zn_indices[2:]
                         atoms_c14_base.symbols[zn_indices_for_fe] = 'Fe'
                         atoms_c14_base.symbols[zn_indices_for_pt] = 'Pt'
                         name = f"Al4Fe2Pt6_C14derived_Subst_a{a:.2f}_c{c:.2f}"
                         log(f"DEBUG: Generated C14-derived Al4Fe2Pt6 instead: {name}", level="DEBUG")
                         yield atoms_c14_base, name
            elif atoms:
                 log(f"WARN: Generated C14 structure for {name} has unexpected atom count: {len(atoms)}", level="WARN")

        except ValueError as ve:
             if "Unknown structure: C14" in str(ve): log(f"DEBUG: bulk skip C14 base", level="DEBUG")
             else: log(f"WARN: Failed generating C14-derived ternary a={a:.2f}, c={c:.2f}: {ve}", level="WARN")
        except Exception as e_c14d:
            log(f"WARN: Failed generating C14-derived ternary a={a:.2f}, c={c:.2f}: {e_c14d}", level="WARN")
                            

def generate_tcp_candidates(species_list: List[str]):
    """4) TCP（Frank–Kasper）・関連相 (ASEバージョン依存回避のため A15 を ase_crystal で定義)"""
    # [修正] 格子定数の範囲と刻み数をconfigから使用
    lattice_constants_a = np.linspace(4.0, 9.0, lattice_steps)
    log("Generating candidates (TCP Phases)...", level="DEBUG")
    if len(species_list) < 2: return
    for (el1, el2), a in product(combinations(species_list, 2), lattice_constants_a):
        
        # --- ▼▼▼ 修正: A15 (Cr3Si) を ase_crystal で定義 ▼▼▼
        # Pm-3n (No. 223), A (6c) at (0.25, 0, 0.5), B (2a) at (0,0,0)
        try:
            name = f"{el1}3{el2}_A15_a{a:.2f}"
            log(f"DEBUG: Trying A15 (manual, Pm-3n): {name}", level="DEBUG")
            atoms1 = ase_crystal(
                [el1, el2],
                basis=[(0.25, 0, 0.5), (0, 0, 0)], # A(6c) と B(2a) のサイトを定義
                spacegroup=223,
                cellpar=[a, a, a, 90, 90, 90],
                onduplicates='warn', primitive_cell=False
            )
            if atoms1 and len(atoms1) == 8: # A:6, B:2
                 atoms1.set_chemical_symbols([el1]*6 + [el2]*2)
                 yield atoms1, name
                 log(f"DEBUG: Successfully generated A15 (manual): {name}", level="DEBUG")
        except Exception as e: 
            log(f"WARN: Failed A15 (manual) {el1}3{el2} a={a:.2f}: {e}\n{traceback.format_exc()}", level="WARN")
        
        try:
            name = f"{el2}3{el1}_A15_a{a:.2f}"
            log(f"DEBUG: Trying A15 (manual, Pm-3n): {name}", level="DEBUG")
            atoms2 = ase_crystal(
                [el2, el1],
                basis=[(0.25, 0, 0.5), (0, 0, 0)], # B(6c) と A(2a) のサイトを定義
                spacegroup=223,
                cellpar=[a, a, a, 90, 90, 90],
                onduplicates='warn', primitive_cell=False
            )
            if atoms2 and len(atoms2) == 8: # B:6, A:2
                 atoms2.set_chemical_symbols([el2]*6 + [el1]*2)
                 yield atoms2, name
                 log(f"DEBUG: Successfully generated A15 (manual): {name}", level="DEBUG")
        except Exception as e: 
            log(f"WARN: Failed A15 (manual) {el2}3{el1} a={a:.2f}: {e}\n{traceback.format_exc()}", level="WARN")
        # --- ▲▲▲ 修正ここまで ▲▲▲
        
def generate_laves_candidates(species_list: List[str]):
    """5) ラーベス相 (ASEバージョン依存回避のため C14/C15 を ase_crystal で定義)"""
    # [修正] 格子定数の範囲と刻み数をconfigから使用
    lattice_constants = np.linspace(4.0, 8.0, lattice_steps)
    log("Generating candidates (Laves Phases, AB2)...", level="DEBUG")
    if len(species_list) < 2: return
    
    # [修正] c/a比の刻みを使用
    ca_ratio_c14 = np.linspace(1.6, 1.7, ca_ratio_steps)[len(np.linspace(1.6, 1.7, ca_ratio_steps))//2] # 理想比に近い中央値

    for (el1, el2), a in product(combinations(species_list, 2), lattice_constants):
        stoich = f'{el1}{el2}2'; stoich_rev = f'{el2}{el1}2'
        
        # --- ▼▼▼ 修正: C14 (MgZn2) を ase_crystal で定義 ▼▼▼
        # P63/mmc (No. 194), A(4f) at (1/3, 2/3, z), B(6h) at (x, 2x, 1/4), B(2a) at (0,0,0)
        c_c14 = a * ca_ratio_c14
        try:
            name = f"{stoich}_C14_a{a:.2f}"; log(f"DEBUG: Trying C14 (manual, P63/mmc): {name}", level="DEBUG")
            atoms = ase_crystal(
                [el1, el2, el2],
                basis=[(1/3, 2/3, 0.062), (0.833, 0.667, 0.25), (0,0,0)], # A(4f), B(6h), B(2a)
                spacegroup=194,
                cellpar=[a, a, c_c14, 90, 90, 120],
                onduplicates='warn', primitive_cell=False
            )
            if atoms and len(atoms) == 12: # A:4, B:8
                 atoms.set_chemical_symbols([el1]*4 + [el2]*8)
                 yield atoms, name
                 log(f"DEBUG: Successfully generated C14 (manual): {name}", level="DEBUG")
        except Exception as e: 
            log(f"WARN: Failed C14 (manual) {stoich} a={a:.2f}: {e}\n{traceback.format_exc()}", level="WARN")

        try:
            name = f"{stoich_rev}_C14_a{a:.2f}"; log(f"DEBUG: Trying C14 (manual, P63/mmc): {name}", level="DEBUG")
            atoms_rev = ase_crystal(
                [el2, el1, el1],
                basis=[(1/3, 2/3, 0.062), (0.833, 0.667, 0.25), (0,0,0)], # B(4f), A(6h), A(2a)
                spacegroup=194,
                cellpar=[a, a, c_c14, 90, 90, 120],
                onduplicates='warn', primitive_cell=False
            )
            if atoms_rev and len(atoms_rev) == 12: # B:4, A:8
                 atoms_rev.set_chemical_symbols([el2]*4 + [el1]*8)
                 yield atoms_rev, name
                 log(f"DEBUG: Successfully generated C14 (manual): {name}", level="DEBUG")
        except Exception as e: 
            log(f"WARN: Failed C14 (manual) {stoich_rev} a={a:.2f}: {e}\n{traceback.format_exc()}", level="WARN")
        # --- ▲▲▲ 修正ここまで ▲▲▲

        # --- ▼▼▼ 修正: C15 (MgCu2) を ase_crystal で定義 ▼▼▼
        # Fd-3m (No. 227), A(8a) at (0,0,0), B(16d) at (0.625, 0.625, 0.625) [ASE/Bilbaoでは (5/8, 5/8, 5/8) を使う]
        try:
            name = f"{stoich}_C15_a{a:.2f}"; log(f"DEBUG: Trying C15 (manual, Fd-3m): {name}", level="DEBUG")
            atoms = ase_crystal(
                [el1, el2],
                basis=[(0, 0, 0), (0.625, 0.625, 0.625)], # A(8a), B(16d)
                spacegroup=227,
                cellpar=[a, a, a, 90, 90, 90],
                onduplicates='warn', primitive_cell=False
            )
            if atoms and len(atoms) == 24: # A:8, B:16
                 atoms.set_chemical_symbols([el1]*8 + [el2]*16)
                 yield atoms, name
                 log(f"DEBUG: Successfully generated C15 (manual): {name}", level="DEBUG")
        except Exception as e: 
            log(f"WARN: Failed C15 (manual) {stoich} a={a:.2f}: {e}\n{traceback.format_exc()}", level="WARN")

        try:
            name = f"{stoich_rev}_C15_a{a:.2f}"; log(f"DEBUG: Trying C15 (manual, Fd-3m): {name}", level="DEBUG")
            atoms_rev = ase_crystal(
                [el2, el1],
                basis=[(0, 0, 0), (0.625, 0.625, 0.625)], # B(8a), A(16d)
                spacegroup=227,
                cellpar=[a, a, a, 90, 90, 90],
                onduplicates='warn', primitive_cell=False
            )
            if atoms_rev and len(atoms_rev) == 24: # B:8, A:16
                 atoms_rev.set_chemical_symbols([el2]*8 + [el1]*16)
                 yield atoms_rev, name
                 log(f"DEBUG: Successfully generated C15 (manual): {name}", level="DEBUG")
        except Exception as e: 
            log(f"WARN: Failed C15 (manual) {stoich_rev} a={a:.2f}: {e}\n{traceback.format_exc()}", level="WARN")
        # --- ▲▲▲ 修正ここまで ▲▲▲
        
# ★★★★★【以下に丸ごと置き換え (generate_doped_alloy_candidates)】★★★★★
def generate_doped_alloy_candidates(species_list: List[str]):
    """
    6) 合金への単一原子または複数原子ドープ系 (ASEバージョン依存回避)
    [強化版]: 複数原子(Pt,Pt)、複数種(Fe,Pt)のドープに対応
    """
    base_structures_mono = ['fcc', 'bcc']
    base_structures_binary = ['L10', 'L12', 'B2']
    supercell_matrices = {
        # "211": [[2, 0, 0], [0, 1, 0], [0, 0, 1]], # 組み合わせが多すぎるため削減
        # "112": [[1, 0, 0], [0, 1, 0], [0, 0, 2]],
        "221": [[2, 0, 0], [0, 2, 0], [0, 0, 1]],
        "222": [[2, 0, 0], [0, 2, 0], [0, 0, 2]], 
    }
    
    lattice_constants = np.linspace(2.8, 5.5, lattice_steps)
    
    # --- ▼▼▼ 修正点: ドープ組み合わせの強化 ▼▼▼ ---
    dopant_combinations = []
    if len(species_list) >= 2:
        # 1. 単原子ドープ
        for dopant in species_list:
            dopant_combinations.append([dopant])
        # 2. 二原子ドープ (同種)
        for dopant in species_list:
             dopant_combinations.append([dopant, dopant])
    if len(species_list) >= 3:
        # 3. 二原子ドープ (異種)
        for combo in combinations(species_list, 2):
            dopant_combinations.append(list(combo))
    # --- ▲▲▲ 修正点 ▲▲▲ ---

    log(f"Generating candidates (Doped Alloys, {len(dopant_combinations)} dopant combos)...", level="DEBUG")
    if len(species_list) < 2: return

    # --- 1. 単元素ベースのドープ ---
    for host_element in species_list:
        
        for base_crystal, a, dopant_elements_to_add, (sc_name, sc_matrix) in product(
            base_structures_mono, lattice_constants, dopant_combinations, supercell_matrices.items()
        ):
            # ドーパントがホストと同じ場合はスキップ
            actual_dopants = [d for d in dopant_elements_to_add if d != host_element]
            if not actual_dopants: continue 

            num_to_dope = len(actual_dopants)
            dopant_str = "".join(sorted(actual_dopants))
            name = f"{host_element}_{base_crystal}_a{a:.2f}_doped_{dopant_str}_sc{sc_name}"
            log(f"DEBUG: Trying doped mono: {name}", level="DEBUG")
            
            try:
                is_cubic = base_crystal in ['fcc', 'bcc']
                unit_cell = bulk(host_element, crystalstructure=base_crystal, a=a, cubic=is_cubic)
                if not unit_cell: continue
                super_cell = ase_make_supercell(unit_cell, sc_matrix)
                if not super_cell or len(super_cell) <= num_to_dope: continue 

                doped_cell = super_cell.copy()
                possible_indices = list(range(len(doped_cell)))
                random.shuffle(possible_indices)
                doped_site_indices = possible_indices[:num_to_dope]

                doped_count = 0
                for site_idx, dopant_symbol in zip(doped_site_indices, actual_dopants):
                    if doped_cell[site_idx].symbol == host_element: 
                        doped_cell[site_idx].symbol = dopant_symbol
                        doped_count += 1
                
                # 期待した数のドープが成功した場合のみ
                if doped_count == num_to_dope:
                    final_symbols = doped_cell.get_chemical_symbols()
                    # ちゃんとホストとドーパントが共存しているか確認
                    if (host_element in final_symbols) and all(d in final_symbols for d in actual_dopants):
                         log(f"DEBUG: Generated doped mono: {name} ({doped_count} doped)", level="DEBUG")
                         yield doped_cell, name
                    else:
                         log(f"DEBUG: Dopant placement failed for {name}, skipping.", level="DEBUG")
                else:
                    log(f"DEBUG: Could only dope {doped_count}/{num_to_dope} atoms for {name}, skipping.", level="DEBUG")

            except Exception as e: log(f"WARN: Failed generating doped mono {name}: {e}", level="WARN")

    # --- 2. 二元合金ベースのドープ (L10, L12, B2) ---
    if len(species_list) >= 3:
        for els_combination in permutations(species_list, 3):
             el1, el2, el3 = els_combination # el1, el2 でベース構造, el3 でドープ
             
             # el3 を含むドープ組み合わせ（例: [el3], [el3, el3], [el3, el1]）
             dopant_combos_for_el3 = [c for c in dopant_combinations if el3 in c]

             for base_crystal, a, dopant_elements_to_add, (sc_name, sc_matrix) in product(
                 base_structures_binary, lattice_constants, dopant_combos_for_el3, supercell_matrices.items()
             ):
                # ドーパントがベース元素(el1, el2)と被る場合がある (例: [el3, el1])
                # el1, el2 以外がドーパントとして扱われる
                actual_dopants = [d for d in dopant_elements_to_add if d not in [el1, el2]]
                if not actual_dopants: continue # ドーパントがベース元素のみだった

                num_to_dope = len(actual_dopants)
                dopant_str = "".join(sorted(actual_dopants))

                formulas_to_try = []
                if base_crystal == 'L10': formulas_to_try = [f"{el1}{el2}", f"{el2}{el1}"]
                elif base_crystal == 'L12': formulas_to_try = [f"{el1}3{el2}", f"{el2}3{el1}"]
                elif base_crystal == 'B2': formulas_to_try = [f"{el1}{el2}", f"{el2}{el1}"] 

                for formula in formulas_to_try:
                    name_base_log = f"{formula}_{base_crystal}_a{a:.2f}_doped_{dopant_str}_sc{sc_name}"
                    log(f"DEBUG: Trying doped binary base: {name_base_log}", level="DEBUG")
                    unit_cell = None; super_cell = None
                    try:
                        if base_crystal == 'B2':
                            atoms_b2 = ase_crystal([el1, el2], basis=[(0, 0, 0), (0.5, 0.5, 0.5)], spacegroup=221, cellpar=[a, a, a, 90, 90, 90])
                            if atoms_b2 and len(atoms_b2)==2:
                                atoms_b2.set_chemical_symbols([el1, el2] if formula == f"{el1}{el2}" else [el2, el1])
                            unit_cell = atoms_b2
                        elif base_crystal == 'L10':
                            atoms_l10 = ase_crystal([el1, el2], basis=[(0, 0, 0), (0.5, 0.5, 0.5)], spacegroup=123, cellpar=[a, a, a, 90, 90, 90], onduplicates='warn', primitive_cell=False)
                            if atoms_l10 and len(atoms_l10)==2:
                                atoms_l10.set_chemical_symbols([el1, el2] if formula == f"{el1}{el2}" else [el2, el1])
                            unit_cell = atoms_l10
                        elif base_crystal == 'L12':
                            atoms_l12 = ase_crystal([el1, el2], basis=[(0, 0, 0), (0.5, 0.5, 0)], spacegroup=221, cellpar=[a, a, a, 90, 90, 90], primitive_cell=False, onduplicates='warn')
                            if atoms_l12 and len(atoms_l12)==4:
                                if formula == f"{el1}3{el2}":
                                    atoms_l12.set_chemical_symbols([el2] * 1 + [el1] * 3) # A3B (A=el1, B=el2)
                                else: # el2}3{el1}
                                    atoms_l12.set_chemical_symbols([el1] * 1 + [el2] * 3) # B3A (A=el1, B=el2)
                            unit_cell = atoms_l12

                        if not unit_cell: continue
                        super_cell = ase_make_supercell(unit_cell, sc_matrix)
                        if not super_cell or len(super_cell) <= num_to_dope: continue

                        # --- 多数派(Maj)サイトと少数派(Min)サイトの両方をドープする ---
                        is_A_maj = (formula == f"{el1}3{el2}" or formula == f"{el1}{el2}")
                        el_maj = el1 if is_A_maj else el2 # 例: Fe (Fe3Al の場合)
                        el_min = el2 if is_A_maj else el1 # 例: Al (Fe3Al の場合)
                        
                        indices_maj_sc = [i for i, sym in enumerate(super_cell.symbols) if sym == el_maj]
                        indices_min_sc = [i for i, sym in enumerate(super_cell.symbols) if sym == el_min]

                        # 1. 多数派サイト (el_maj) をドープ
                        if indices_maj_sc and len(indices_maj_sc) >= num_to_dope:
                            doped_cell_maj = super_cell.copy()
                            sites_to_dope_maj = random.sample(indices_maj_sc, num_to_dope)
                            
                            for site_idx, dopant_symbol in zip(sites_to_dope_maj, actual_dopants):
                                doped_cell_maj[site_idx].symbol = dopant_symbol
                            
                            name_maj = f"{formula}_{base_crystal}_a{a:.2f}_dopedMaj_{dopant_str}_sc{sc_name}"
                            log(f"DEBUG: Trying doped binary (Maj): {name_maj}", level="DEBUG")
                            
                            final_symbols_maj = doped_cell_maj.get_chemical_symbols()
                            if set(final_symbols_maj) == {el1, el2, el3}:
                                log(f"DEBUG: Generated doped binary (Maj): {name_maj}", level="DEBUG")
                                yield doped_cell_maj, name_maj
                            else:
                                log(f"DEBUG: Skipped doped binary (Maj) {name_maj} - wrong final composition {set(final_symbols_maj)}", level="DEBUG")

                        # 2. 少数派サイト (el_min) をドープ
                        if indices_min_sc and len(indices_min_sc) >= num_to_dope:
                            doped_cell_min = super_cell.copy()
                            sites_to_dope_min = random.sample(indices_min_sc, num_to_dope)

                            for site_idx, dopant_symbol in zip(sites_to_dope_min, actual_dopants):
                                doped_cell_min[site_idx].symbol = dopant_symbol

                            name_min = f"{formula}_{base_crystal}_a{a:.2f}_dopedMin_{dopant_str}_sc{sc_name}"
                            log(f"DEBUG: Trying doped binary (Min): {name_min}", level="DEBUG")

                            final_symbols_min = doped_cell_min.get_chemical_symbols()
                            if set(final_symbols_min) == {el1, el2, el3}:
                                log(f"DEBUG: Generated doped binary (Min): {name_min}", level="DEBUG")
                                yield doped_cell_min, name_min
                            else:
                                log(f"DEBUG: Skipped doped binary (Min) {name_min} - wrong final composition {set(final_symbols_min)}", level="DEBUG")

                    except ValueError as ve:
                        if unit_cell is None: log(f"DEBUG: bulk/ase_crystal failed for {formula} {base_crystal} a={a:.2f}: {ve}", level="DEBUG")
                        else: log(f"WARN: ValueError for {name_base_log}: {ve}", level="WARN")
                    except Exception as e: log(f"WARN: Error for {name_base_log}: {e}", level="WARN")
# ★★★★★【置き換えここまで】★★★★★

# ★★★★★【ここから新規追加 (generate_strained_candidates)】★★★★★
def generate_strained_candidates(species_list: List[str]):
    """
    19) 歪み構造 (Strained Models)
    代表的な構造（単体、二元、三元）に体系的な歪み（単軸、二軸、せん断）を加える。
    これにより、特定の原子間距離を精密に調整する。
    """
    log("Generating candidates (Strained Prototypes)...", level="DEBUG")
    
    # 歪みを適用するベース構造を生成するジェネレータ
    # (doped_alloy や defect, surface, random_alloy は除外)
    base_generators = [
        generate_elemental_candidates,
        generate_simple_prototype_candidates,
        generate_intermetallic_candidates, 
        generate_specific_ternary_phases,
        generate_tcp_candidates,
        generate_laves_candidates,
        generate_orthorhombic_candidates,
        generate_ternary_fcc_derivates,
        generate_ternary_b2_derivates,
        generate_ternary_hexagonal_derivates,
        generate_perovskite_analogues,
    ]
    
    # configから歪みの設定を読み込む
    max_epsilon = hdnnp_config.SURROGATE_DESIGN_MAX_STRAIN
    strain_steps = hdnnp_config.SURROGATE_DESIGN_STRAIN_STEPS
    
    strains = {}
    if strain_steps > 0:
        # 0を含まない正負の歪みを生成 (例: -0.1, -0.05, 0.05, 0.1)
        epsilon_values_pos = np.linspace(0, max_epsilon, strain_steps + 1)[1:] 
        epsilon_values = np.unique(np.concatenate([-epsilon_values_pos, epsilon_values_pos]))
        
        for i, epsilon in enumerate(epsilon_values):
            s_name = f"s{i+1}" # (s1, s2, ...)
            
            # 単軸歪み (Uniaxial)
            strains[f"uniaxial_x_{s_name}"] = np.array([[1 + epsilon, 0, 0], [0, 1, 0], [0, 0, 1]])
            strains[f"uniaxial_y_{s_name}"] = np.array([[1, 0, 0], [0, 1 + epsilon, 0], [0, 0, 1]])
            strains[f"uniaxial_z_{s_name}"] = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1 + epsilon]])
            
            # 二軸歪み (Biaxial)
            strains[f"biaxial_xy_{s_name}"] = np.array([[1 + epsilon, 0, 0], [0, 1 + epsilon, 0], [0, 0, 1]])
            strains[f"biaxial_xz_{s_name}"] = np.array([[1 + epsilon, 0, 0], [0, 1, 0], [0, 0, 1 + epsilon]])
            strains[f"biaxial_yz_{s_name}"] = np.array([[1, 0, 0], [0, 1 + epsilon, 0], [0, 0, 1 + epsilon]])

            # せん断歪み (Shear)
            strains[f"shear_xy_{s_name}"] = np.array([[1, epsilon, 0], [epsilon, 1, 0], [0, 0, 1]])
            strains[f"shear_xz_{s_name}"] = np.array([[1, 0, epsilon], [0, 1, 0], [epsilon, 0, 1]])
            strains[f"shear_yz_{s_name}"] = np.array([[1, 0, 0], [0, 1, epsilon], [0, epsilon, 1]])
            
            # 体積保存歪み (Volume Conserving)
            inv_sqrt_eps = 1.0 / np.sqrt(1 + epsilon)
            strains[f"vol_conserve_x_{s_name}"] = np.array([[1 + epsilon, 0, 0],
                                                          [0, inv_sqrt_eps, 0],
                                                          [0, 0, inv_sqrt_eps]]) 

    if not strains:
        log("DEBUG: Skipping strained candidates (strain_steps=0 or max_epsilon=0).", level="DEBUG")
        return

    generated_base_count = 0
    generated_strained_count = 0

    for generator_func in base_generators:
        generator_name = generator_func.__name__
        try:
            # 歪みベース用の構造はラットリングしない (rattled=False)
            # ※ generate_rattled_candidates 自身が呼ばれた場合は、内部の rattled=False は無視される
            base_structures = generator_func(species_list) 
            
            for base_atoms, base_name in base_structures:
                generated_base_count += 1
                if base_atoms is None or len(base_atoms) == 0: continue

                # (rattledジェネレータが生成したものは、さらに歪ませない)
                if "_rattled_" in base_name:
                    continue

                for strain_name, strain_matrix in strains.items():
                    try:
                        strained_atoms = base_atoms.copy()
                        # F = (I + e)
                        # new_cell = cell @ F.T (ASEの規約)
                        new_cell = strained_atoms.cell @ strain_matrix.T 
                        strained_atoms.set_cell(new_cell, scale_atoms=True)

                        # 近すぎる原子がいないかチェック
                        too_close = False
                        final_symbols = strained_atoms.get_chemical_symbols()
                        dists = strained_atoms.get_all_distances(mic=True)
                        for i, j in combinations(range(len(strained_atoms)), 2):
                            min_r1 = get_covalent_radius(final_symbols[i])
                            min_r2 = get_covalent_radius(final_symbols[j])
                            if dists[i,j] < (min_r1 + min_r2) * 0.75: # 共有結合半径の80%より近い
                                too_close = True
                                break
                        if too_close:
                            log(f"DEBUG: Skipping strained structure {base_name}_{strain_name} due to close atoms.", level="DEBUG")
                            continue

                        strained_name = f"{base_name}_strain_{strain_name}"
                        log(f"DEBUG: Generated strained candidate: {strained_name}", level="DEBUG")
                        yield strained_atoms, strained_name
                        generated_strained_count += 1
                        
                    except Exception as e_strain:
                        log(f"WARN: Failed applying strain {strain_name} to {base_name}: {e_strain}", level="WARN")

        except Exception as e_gen:
             log(f"WARN: Error in base generator {generator_name} for strain: {e_gen}", level="WARN")

    log(f"DEBUG: Generated {generated_strained_count} strained structures from {generated_base_count} unique base structures.", level="DEBUG")
# ★★★★★【新規追加ここまで】★★★★★

# === ▼▼▼ 提案 3b: 修正・拡張版 (ラットリングの数を増強) ▼▼▼ ===
def generate_rattled_candidates(species_list: List[str]):
    """(15) 既知の原型構造にランダム変位（ラットリング）を加えた候補"""
    log("Generating candidates (Rattled Prototypes)...", level="DEBUG")
    
    # --- ▼▼▼ 修正点 ▼▼▼ ---
    rattle_strength_min = 0.05 # 最小変位 (Å)
    rattle_strength_max = 1.0 # 最大変位 (Å) (0.20 から 0.30 に増加)
    num_rattles_per_structure = 20 # 1つの原型から生成する数 (3 から 10 に増加)
    # --- ▲▲▲ 修正点 ▲▲▲ ---
    
    # ラットリングのベース構造生成用に、格子定数の試行回数を減らす
    lattice_constants_small = np.linspace(3.0, 4.5, 3) # (3.0, 3.75, 4.5)
    lattice_constants_large = np.linspace(4.5, 6.5, 3) # (4.5, 5.5, 6.5)
    lattice_constants_hex_a = np.linspace(2.5, 4.5, 3) # (2.5, 3.5, 4.5)
    ca_ratio_ideal = 1.633 # hcp, wurtzite, C14, DO19 などの標準的な c/a 比
    
    base_structures_to_rattle = [] # (atoms, name) のタプルを格納

    # --- 1. Elemental (fcc, bcc) ---
    for el, a in product(species_list, lattice_constants_small):
        for crystal in ['fcc', 'bcc']:
            try:
                atoms = bulk(el, crystal, a=a, cubic=True)
                if atoms and len(atoms) > 0:
                    base_structures_to_rattle.append((atoms.copy(), f"{el}_{crystal}_a{a:.2f}"))
            except Exception: continue 

    # --- 2. Common Binary (L12, L10, B1, B2, B3, Wurtzite) ---
    if len(species_list) >= 2:
        # L12 (A3B, B3A) @ large
        for (el1, el2), a in product(combinations(species_list, 2), lattice_constants_large):
            try: # A3B
                atoms_a3b = bulk(f"{el1}3{el2}", 'L12', a=a)
                if atoms_a3b and len(atoms_a3b) > 0: base_structures_to_rattle.append((atoms_a3b.copy(), f"{el1}3{el2}_L12_a{a:.2f}"))
            except Exception: continue
            try: # B3A
                atoms_b3a = bulk(f"{el2}3{el1}", 'L12', a=a)
                if atoms_b3a and len(atoms_b3a) > 0: base_structures_to_rattle.append((atoms_b3a.copy(), f"{el2}3{el1}_L12_a{a:.2f}"))
            except Exception: continue
        
        # L10, B1(rocksalt), B2(cscl), B3(zincblende) @ small
        for (el1, el2), a in product(combinations(species_list, 2), lattice_constants_small):
            for crystal_name in ['L10', 'rocksalt', 'cscl', 'zincblende']:
                try: # AB
                    atoms_ab = bulk(f"{el1}{el2}", crystal_name, a=a, cubic=(crystal_name!='L10'))
                    if atoms_ab and len(atoms_ab) > 0: base_structures_to_rattle.append((atoms_ab.copy(), f"{el1}{el2}_{crystal_name}_a{a:.2f}"))
                except Exception: continue
                try: # BA (cscl 以外)
                    if crystal_name != 'cscl':
                        atoms_ba = bulk(f"{el2}{el1}", crystal_name, a=a, cubic=(crystal_name!='L10'))
                        if atoms_ba and len(atoms_ba) > 0: base_structures_to_rattle.append((atoms_ba.copy(), f"{el2}{el1}_{crystal_name}_a{a:.2f}"))
                except Exception: continue

        # Wurtzite (Hexagonal)
        for (el1, el2), a in product(combinations(species_list, 2), lattice_constants_hex_a):
            try: # AB
                atoms_ab = bulk(f"{el1}{el2}", 'wurtzite', a=a, c=a*ca_ratio_ideal)
                if atoms_ab and len(atoms_ab) > 0: base_structures_to_rattle.append((atoms_ab.copy(), f"{el1}{el2}_wurtzite_a{a:.2f}"))
            except Exception: continue
            try: # BA
                atoms_ba = bulk(f"{el2}{el1}", 'wurtzite', a=a, c=a*ca_ratio_ideal)
                if atoms_ba and len(atoms_ba) > 0: base_structures_to_rattle.append((atoms_ba.copy(), f"{el2}{el1}_wurtzite_a{a:.2f}"))
            except Exception: continue

    # --- 3. Other Binary (A15, C14, C15, DO19) ---
    if len(species_list) >= 2:
        # A15 (A3B, B3A) @ large
        for (el1, el2), a in product(combinations(species_list, 2), lattice_constants_large):
            try: # A3B
                atoms_a15 = bulk(f'{el1}3{el2}', 'A15', a=a)
                if atoms_a15 and len(atoms_a15) > 0: base_structures_to_rattle.append((atoms_a15.copy(), f"{el1}3{el2}_A15_a{a:.2f}"))
            except Exception: continue
            try: # B3A
                atoms_a15_rev = bulk(f'{el2}3{el1}', 'A15', a=a)
                if atoms_a15_rev and len(atoms_a15_rev) > 0: base_structures_to_rattle.append((atoms_a15_rev.copy(), f"{el2}3{el1}_A15_a{a:.2f}"))
            except Exception: continue
        
        # C15 (AB2, B2A) @ large
        for (el1, el2), a in product(combinations(species_list, 2), lattice_constants_large):
            try: # AB2
                atoms_c15 = bulk(f'{el1}{el2}2', 'C15', a=a)
                if atoms_c15 and len(atoms_c15) > 0: base_structures_to_rattle.append((atoms_c15.copy(), f"{el1}{el2}2_C15_a{a:.2f}"))
            except Exception: continue
            try: # B2A
                atoms_c15_rev = bulk(f'{el2}{el1}2', 'C15', a=a)
                if atoms_c15_rev and len(atoms_c15_rev) > 0: base_structures_to_rattle.append((atoms_c15_rev.copy(), f"{el2}{el1}2_C15_a{a:.2f}"))
            except Exception: continue

        # C14, DO19 (Hexagonal)
        for (el1, el2), a in product(combinations(species_list, 2), lattice_constants_hex_a):
            c = a * ca_ratio_ideal
            # C14 (AB2, B2A)
            try: # AB2
                atoms_c14 = bulk(f'{el1}{el2}2', 'C14', a=a, c=c)
                if atoms_c14 and len(atoms_c14) > 0: base_structures_to_rattle.append((atoms_c14.copy(), f"{el1}{el2}2_C14_a{a:.2f}"))
            except Exception: continue
            try: # B2A
                atoms_c14_rev = bulk(f'{el2}{el1}2', 'C14', a=a, c=c)
                if atoms_c14_rev and len(atoms_c14_rev) > 0: base_structures_to_rattle.append((atoms_c14_rev.copy(), f"{el2}{el1}2_C14_a{a:.2f}"))
            except Exception: continue
            
            # DO19 (A3B, B3A)
            try: # A3B
                atoms_do19 = ase_crystal([el1, el2], basis=[(0.833, 0.667, 0.25), (0.333, 0.667, 0.75)], spacegroup=194, cellpar=[a, a, c, 90, 90, 120], primitive_cell=False, onduplicates='warn')
                if atoms_do19 and len(atoms_do19) == 8:
                    atoms_do19.set_chemical_symbols([el1]*6 + [el2]*2); base_structures_to_rattle.append((atoms_do19.copy(), f"{el1}3{el2}_DO19_a{a:.2f}"))
            except Exception: continue
            try: # B3A
                atoms_do19_rev = ase_crystal([el2, el1], basis=[(0.833, 0.667, 0.25), (0.333, 0.667, 0.75)], spacegroup=194, cellpar=[a, a, c, 90, 90, 120], primitive_cell=False, onduplicates='warn')
                if atoms_do19_rev and len(atoms_do19_rev) == 8:
                    atoms_do19_rev.set_chemical_symbols([el2]*6 + [el1]*2); base_structures_to_rattle.append((atoms_do19_rev.copy(), f"{el2}3{el1}_DO19_a{a:.2f}"))
            except Exception: continue

    # --- 4. Common Ternary (L21, C1b, Perovskite) ---
    if len(species_list) >= 3:
        for (el1, el2, el3), a in product(permutations(species_list, 3), lattice_constants_large):
            # L21 (Full Heusler, X2YZ)
            try:
                formula_l21 = f'{el1}2{el2}{el3}'
                name = f"{formula_l21}_L21_Heusler_a{a:.2f}"
                atoms = ase_crystal([el1, el2, el3], basis=[(0.25, 0.25, 0.25), (0, 0, 0), (0.5, 0.5, 0.5)], spacegroup=225, cellpar=[a, a, a, 90, 90, 90], onduplicates='warn', primitive_cell=False)
                if atoms and len(atoms) == 16:
                    atoms.set_chemical_symbols([el1]*8 + [el2]*4 + [el3]*4)
                    base_structures_to_rattle.append((atoms.copy(), name))
            except Exception as e_l21: log(f"WARN: Failed L21 Heusler base for rattling: {e_l21}", level="WARN")

            # C1b (Half Heusler, XYZ)
            try:
                formula_c1b = f'{el1}{el2}{el3}'
                name = f"{formula_c1b}_C1b_HalfHeusler_a{a:.2f}"
                atoms = ase_crystal([el1, el2, el3], basis=[(0, 0, 0), (0.25, 0.25, 0.25), (0.5, 0.5, 0.5)], spacegroup=216, cellpar=[a, a, a, 90, 90, 90], onduplicates='warn', primitive_cell=False)
                if atoms and len(atoms) == 12:
                    atoms.set_chemical_symbols([el1]*4 + [el2]*4 + [el3]*4)
                    base_structures_to_rattle.append((atoms.copy(), name))
            except Exception as e_c1b: log(f"WARN: Failed C1b HalfHeusler base for rattling: {e_c1b}", level="WARN")

        # Perovskite Analogues @ small
        for (elA, elB, elX), a in product(permutations(species_list, 3), lattice_constants_small):
            try: # Anti-Perovskite A3B
                name = f"{elA}3{elB}_AntiPerovskite_a{a:.2f}"
                atoms = ase_crystal([elA, elB], basis=[(0.5, 0.5, 0), (0, 0, 0)], spacegroup=221, cellpar=[a, a, a, 90, 90, 90], primitive_cell=False, onduplicates='warn')
                if atoms and len(atoms) == 4: 
                    atoms.set_chemical_symbols([elA]*3 + [elB]*1); base_structures_to_rattle.append((atoms.copy(), name))
            except Exception: continue
            try: # Perovskite AB3
                name = f"{elA}{elB}3_Perovskite_a{a:.2f}"
                atoms = ase_crystal([elA, elB], basis=[(0, 0, 0), (0.5, 0.5, 0)], spacegroup=221, cellpar=[a, a, a, 90, 90, 90], primitive_cell=False, onduplicates='warn')
                if atoms and len(atoms) == 4: 
                    atoms.set_chemical_symbols([elA]*1 + [elB]*3); base_structures_to_rattle.append((atoms.copy(), name))
            except Exception: continue

    # --- 5. 生成ループ (ラットリング) ---
    log(f"  Base structures identified for rattling: {len(base_structures_to_rattle)}", level="DEBUG")
    for base_atoms, base_name in base_structures_to_rattle:
        if not base_atoms or len(base_atoms) == 0:
            continue

        # (5a) 元の構造 (歪みなし) をそのまま yield
        log(f"DEBUG: Yielding base structure (un-rattled): {base_name}", level="DEBUG")
        yield base_atoms.copy(), base_name

        # (5b) ラットリングした構造を N 回 yield
        for i in range(num_rattles_per_structure):
            rattled_atoms = base_atoms.copy()
            
            # 各原子にランダムな変位を加える
            strength = np.random.uniform(rattle_strength_min, rattle_strength_max)
            
            # [-strength, +strength] の範囲でランダムな変位ベクトルを生成
            displacements = (np.random.rand(len(rattled_atoms), 3) - 0.5) * 2.0 * strength
            
            rattled_atoms.positions += displacements
            
            # 座標をセル内にラップする (PBCのため)
            rattled_atoms.wrap(pbc=True)
            
            rattled_name = f"{base_name}_rattled_s{strength:.2f}_n{i}"
            log(f"DEBUG: Generated rattled candidate: {rattled_name}", level="DEBUG")
            yield rattled_atoms, rattled_name
# === ▲▲▲ 提案 3b: 修正・拡張版ここまで ▲▲▲ ===

    # --- 4. Common Ternary (L21, C1b, Perovskite) ---
    if len(species_list) >= 3:
        for (el1, el2, el3), a in product(permutations(species_list, 3), lattice_constants_large):
            # L21 (Full Heusler, X2YZ)
            try:
                formula_l21 = f'{el1}2{el2}{el3}'
                name = f"{formula_l21}_L21_Heusler_a{a:.2f}"
                atoms = ase_crystal([el1, el2, el3], basis=[(0.25, 0.25, 0.25), (0, 0, 0), (0.5, 0.5, 0.5)], spacegroup=225, cellpar=[a, a, a, 90, 90, 90], onduplicates='warn', primitive_cell=False)
                if atoms and len(atoms) == 16:
                    atoms.set_chemical_symbols([el1]*8 + [el2]*4 + [el3]*4)
                    base_structures_to_rattle.append((atoms.copy(), name))
            except Exception as e_l21: log(f"WARN: Failed L21 Heusler base for rattling: {e_l21}", level="WARN")

            # C1b (Half Heusler, XYZ)
            try:
                formula_c1b = f'{el1}{el2}{el3}'
                name = f"{formula_c1b}_C1b_HalfHeusler_a{a:.2f}"
                atoms = ase_crystal([el1, el2, el3], basis=[(0, 0, 0), (0.25, 0.25, 0.25), (0.5, 0.5, 0.5)], spacegroup=216, cellpar=[a, a, a, 90, 90, 90], onduplicates='warn', primitive_cell=False)
                if atoms and len(atoms) == 12:
                    atoms.set_chemical_symbols([el1]*4 + [el2]*4 + [el3]*4)
                    base_structures_to_rattle.append((atoms.copy(), name))
            except Exception as e_c1b: log(f"WARN: Failed C1b HalfHeusler base for rattling: {e_c1b}", level="WARN")

        # Perovskite Analogues @ small
        for (elA, elB, elX), a in product(permutations(species_list, 3), lattice_constants_small):
            try: # Anti-Perovskite A3B
                name = f"{elA}3{elB}_AntiPerovskite_a{a:.2f}"
                atoms = ase_crystal([elA, elB], basis=[(0.5, 0.5, 0), (0, 0, 0)], spacegroup=221, cellpar=[a, a, a, 90, 90, 90], primitive_cell=False, onduplicates='warn')
                if atoms and len(atoms) == 4: 
                    atoms.set_chemical_symbols([elA]*3 + [elB]*1); base_structures_to_rattle.append((atoms.copy(), name))
            except Exception: continue
            try: # Perovskite AB3
                name = f"{elA}{elB}3_Perovskite_a{a:.2f}"
                atoms = ase_crystal([elA, elB], basis=[(0, 0, 0), (0.5, 0.5, 0)], spacegroup=221, cellpar=[a, a, a, 90, 90, 90], primitive_cell=False, onduplicates='warn')
                if atoms and len(atoms) == 4: 
                    atoms.set_chemical_symbols([elA]*1 + [elB]*3); base_structures_to_rattle.append((atoms.copy(), name))
            except Exception: continue

    # --- 5. 生成ループ (ラットリング) ---
    log(f"  Base structures identified for rattling: {len(base_structures_to_rattle)}", level="DEBUG")
    for base_atoms, base_name in base_structures_to_rattle:
        if not base_atoms or len(base_atoms) == 0:
            continue

        # (5a) 元の構造 (歪みなし) をそのまま yield
        log(f"DEBUG: Yielding base structure (un-rattled): {base_name}", level="DEBUG")
        yield base_atoms.copy(), base_name

        # (5b) ラットリングした構造を N 回 yield
        for i in range(num_rattles_per_structure):
            rattled_atoms = base_atoms.copy()
            
            # 各原子にランダムな変位を加える
            strength = np.random.uniform(rattle_strength_min, rattle_strength_max)
            
            # [-strength, +strength] の範囲でランダムな変位ベクトルを生成
            displacements = (np.random.rand(len(rattled_atoms), 3) - 0.5) * 2.0 * strength
            
            rattled_atoms.positions += displacements
            
            # 座標をセル内にラップする (PBCのため)
            rattled_atoms.wrap(pbc=True)
            
            rattled_name = f"{base_name}_rattled_s{strength:.2f}_n{i}"
            log(f"DEBUG: Generated rattled candidate: {rattled_name}", level="DEBUG")
            yield rattled_atoms, rattled_name
# === ▲▲▲ 提案 3b: 修正・拡張版ここまで ▲▲▲ ===

# ★★★★★【修正版: generate_surface_candidates】★★★★★
def generate_surface_candidates(species_list: List[str]):
    """
    16) 表面・吸着モデル (Slab & Adsorption Models)
    スコア上位のバルク構造 (L12, L21, B2) をベースに、低指数面のスラブおよび
    単原子吸着モデルを生成する。
    """
    log("Generating candidates (Surface and Adsorption Models)...", level="DEBUG")
    
    # Al-Fe-Pt 系が前提
    if not {"Al", "Fe", "Pt"}.issubset(set(species_list)):
        log("DEBUG: Skipping surface generation, requires Al, Fe, Pt.", level="DEBUG")
        return

    # 格子定数の試行回数を減らす (configから読み込み、1/3程度に)
    lattice_steps_small = max(1, int(hdnnp_config.SURROGATE_DESIGN_LATTICE_STEPS // 3))
    
    # スコア上位の構造タイプに基づき、格子定数範囲を設定
    lattice_constants_l12 = np.linspace(3.5, 4.5, lattice_steps_small)
    lattice_constants_l21 = np.linspace(5.5, 6.5, lattice_steps_small)
    lattice_constants_b2 = np.linspace(2.8, 3.5, lattice_steps_small)

    facets = [(1, 0, 0), (1, 1, 0), (1, 1, 1)] # 試行する低指数面
    layers = 4         # スラブの層数
    vacuum = 10.0      # 真空層の厚さ (Å)
    adsorption_heights = [1.8, 2.2] # 試行する吸着高さ (Å)
    
    # 構築するバルク構造の定義リスト
    base_bulks_to_build: List[Tuple[str, str, float, List[str], dict]] = []
    
    for a in lattice_constants_l12:
        # Fe3Al (L12)
        base_bulks_to_build.append((f"Fe3Al_L12_a{a:.2f}", "L12_Fe3Al", a, ["Fe", "Al"], {}))
        # Al3Fe (L12)
        base_bulks_to_build.append((f"Al3Fe_L12_a{a:.2f}", "L12_Al3Fe", a, ["Al", "Fe"], {}))
    
    for a in lattice_constants_l21:
        # Al2FePt (L21)
        base_bulks_to_build.append((f"Al2FePt_L21_a{a:.2f}", "L21_Al2FePt", a, ["Al", "Fe", "Pt"], {}))

    for a in lattice_constants_b2:
         # FeAl (B2)
         base_bulks_to_build.append((f"FeAl_B2_a{a:.2f}", "B2_FeAl", a, ["Fe", "Al"], {}))

    log(f"Generating surfaces based on {len(base_bulks_to_build)} bulk prototypes...", level="DEBUG")

    # バルク構築 -> スラブ生成 -> 吸着原子追加 のループ
    for (name, type, a, symbols, kwargs) in base_bulks_to_build:
        bulk_atoms = None
        try:
            # 既存のジェネレータと同様に、ase_crystal を使ってバルクを定義
            if type == "L12_Fe3Al":
                # ★★★ 修正 ★★★ (cellpar=[...] をキーワード引数として指定)
                bulk_atoms = ase_crystal(["Al", "Fe"], basis=[(0, 0, 0), (0.5, 0.5, 0)], spacegroup=221, cellpar=[a, a, a, 90, 90, 90], primitive_cell=False, onduplicates='warn')
                if bulk_atoms and len(bulk_atoms) == 4: bulk_atoms.set_chemical_symbols(["Al"] * 1 + ["Fe"] * 3) # Al at 1a, Fe at 3c
            elif type == "L12_Al3Fe":
                # ★★★ 修正 ★★★ (cellpar=[...] をキーワード引数として指定)
                bulk_atoms = ase_crystal(["Fe", "Al"], basis=[(0, 0, 0), (0.5, 0.5, 0)], spacegroup=221, cellpar=[a, a, a, 90, 90, 90], primitive_cell=False, onduplicates='warn')
                if bulk_atoms and len(bulk_atoms) == 4: bulk_atoms.set_chemical_symbols(["Fe"] * 1 + ["Al"] * 3) # Fe at 1a, Al at 3c
            elif type == "L21_Al2FePt":
                # ★★★ 修正 ★★★ (cellpar=[...] をキーワード引数として指定)
                bulk_atoms = ase_crystal(["Al", "Fe", "Pt"], basis=[(0.25, 0.25, 0.25), (0, 0, 0), (0.5, 0.5, 0.5)], spacegroup=225, cellpar=[a, a, a, 90, 90, 90], onduplicates='warn', primitive_cell=False)
                if bulk_atoms and len(bulk_atoms) == 16: bulk_atoms.set_chemical_symbols(["Al"]*8 + ["Fe"]*4 + ["Pt"]*4) # X2YZ (Al2FePt)
            elif type == "B2_FeAl":
                 # (この呼び出しは元から正しかった)
                 bulk_atoms = ase_crystal(["Fe", "Al"], basis=[(0, 0, 0), (0.5, 0.5, 0.5)], spacegroup=221, cellpar=[a, a, a, 90, 90, 90])
                 if bulk_atoms and len(bulk_atoms) == 2: bulk_atoms.set_chemical_symbols(["Fe", "Al"])

            if bulk_atoms is None or len(bulk_atoms) == 0:
                log(f"DEBUG: Failed to build bulk for {name}", level="DEBUG")
                continue

        except Exception as e_bulk:
            log(f"WARN: Failed to build bulk {name}: {e_bulk}", level="WARN")
            continue

        # 3. このバルクからスラブを生成
        for facet in facets:
            slab_atoms = None
            try:
                facet_name = f"{facet[0]}{facet[1]}{facet[2]}"
                slab_name = f"{name}_slab_{facet_name}_L{layers}V{vacuum:.0f}"
                # periodic=True にして面内周期を持つスラブを作成
                slab_atoms = surface(bulk_atoms, facet, layers, vacuum, periodic=True) 
                
                if slab_atoms is None or len(slab_atoms) == 0:
                    continue
                    
                # スコアリング関数が mic=True で動作するために PBC=True に設定
                slab_atoms.pbc = (True, True, True) 
                
                log(f"DEBUG: Generated slab: {slab_name}", level="DEBUG")
                yield slab_atoms.copy(), slab_name # 【Yield 1: 清浄表面】

            except Exception as e_slab:
                log(f"WARN: Failed to create slab {name} facet {facet}: {e_slab}", level="WARN")
                continue # スラブ作成失敗時はこの面をスキップ

            # 4. このスラブに吸着モデルを生成
            if slab_atoms:
                for adsorbate_symbol in species_list: # Al, Fe, Pt
                    for height in adsorption_heights:
                        # (111)面は 'fcc'/'hcp' サイトが定義されやすい
                        if facet == (1, 1, 1):
                            sites_to_try = ['fcc', 'hcp', 'ontop']
                        else: # (100), (110) は 'ontop', 'bridge' が主
                            sites_to_try = ['ontop', 'bridge'] 
                        
                        for site in sites_to_try: 
                            ads_atoms = None
                            try:
                                ads_atoms = slab_atoms.copy()
                                ads_name = f"{name}_slab_{facet_name}_ads_{adsorbate_symbol}_{site}_h{height:.1f}"
                                
                                add_adsorbate(ads_atoms, adsorbate_symbol, height=height, position=site)
                                
                                ads_atoms.pbc = (True, True, True) # PBCを確実に設定
                                
                                log(f"DEBUG: Generated adsorption: {ads_name}", level="DEBUG")
                                yield ads_atoms, ads_name # 【Yield 2: 吸着表面】

                            except Exception as e_ads:
                                # add_adsorbate は指定したサイトが見つからないと例外を発生させる
                                log(f"DEBUG: Failed adsorption {ads_name} (Site '{site}' likely unavailable): {e_ads}", level="DEBUG")
                                continue
# ★★★★★【修正版ここまで】★★★★★

# ★★★★★【ここから新規追加 (generate_defect_candidates)】★★★★★
def generate_defect_candidates(species_list: List[str]):
    """
    17) 点欠陥モデル (Vacancy & Interstitial Models)
    スコア上位のバルク構造 (L12, L21, B2) のスーパーセルをベースに、
    原子空孔 (Vacancy) と格子間原子 (Interstitial) を導入する。
    """
    log("Generating candidates (Point Defect Models)...", level="DEBUG")

    if not {"Al", "Fe", "Pt"}.issubset(set(species_list)):
        log("DEBUG: Skipping defect generation, requires Al, Fe, Pt.", level="DEBUG")
        return

    # 格子定数の試行回数を減らす
    lattice_steps_small = max(1, int(hdnnp_config.SURROGATE_DESIGN_LATTICE_STEPS // 3))
    
    lattice_constants_l12 = np.linspace(3.5, 4.5, lattice_steps_small)
    lattice_constants_l21 = np.linspace(5.5, 6.5, lattice_steps_small)
    lattice_constants_b2 = np.linspace(2.8, 3.5, lattice_steps_small)

    # ベースとなるユニットセルの定義
    base_unit_cells: List[Tuple[Atoms, str]] = []
    
    try:
        # L12 (Fe3Al, Al3Fe)
        for a in lattice_constants_l12:
            a_l12_fe = ase_crystal(["Al", "Fe"], basis=[(0, 0, 0), (0.5, 0.5, 0)], spacegroup=221, cellpar=[a, a, a, 90, 90, 90], primitive_cell=False, onduplicates='warn')
            if a_l12_fe and len(a_l12_fe) == 4:
                a_l12_fe.set_chemical_symbols(["Al"] * 1 + ["Fe"] * 3)
                base_unit_cells.append((a_l12_fe, f"Fe3Al_L12_a{a:.2f}"))
            
            a_l12_al = ase_crystal(["Fe", "Al"], basis=[(0, 0, 0), (0.5, 0.5, 0)], spacegroup=221, cellpar=[a, a, a, 90, 90, 90], primitive_cell=False, onduplicates='warn')
            if a_l12_al and len(a_l12_al) == 4:
                a_l12_al.set_chemical_symbols(["Fe"] * 1 + ["Al"] * 3)
                base_unit_cells.append((a_l12_al, f"Al3Fe_L12_a{a:.2f}"))

        # L21 (Al2FePt)
        for a in lattice_constants_l21:
            a_l21 = ase_crystal(["Al", "Fe", "Pt"], basis=[(0.25, 0.25, 0.25), (0, 0, 0), (0.5, 0.5, 0.5)], spacegroup=225, cellpar=[a, a, a, 90, 90, 90], onduplicates='warn', primitive_cell=False)
            if a_l21 and len(a_l21) == 16:
                a_l21.set_chemical_symbols(["Al"]*8 + ["Fe"]*4 + ["Pt"]*4)
                base_unit_cells.append((a_l21, f"Al2FePt_L21_a{a:.2f}"))

        # B2 (FeAl)
        for a in lattice_constants_b2:
            a_b2 = ase_crystal(["Fe", "Al"], basis=[(0, 0, 0), (0.5, 0.5, 0.5)], spacegroup=221, cellpar=[a, a, a, 90, 90, 90])
            if a_b2 and len(a_b2) == 2:
                a_b2.set_chemical_symbols(["Fe", "Al"])
                base_unit_cells.append((a_b2, f"FeAl_B2_a{a:.2f}"))

    except Exception as e_bulk:
        log(f"WARN: Failed during defect base cell creation: {e_bulk}", level="WARN")

    # スーパーセル行列 (2x2x2)
    P_matrix = [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
    
    # 格子間サイト (分数座標)
    # fcc/L12/L21 ベース
    interstitial_sites_fcc = {
        "octa_cell": [0.5, 0.5, 0.5], # セル中心 (八面体)
        "tetra_cell": [0.25, 0.25, 0.25], # 1/4 (四面体)
        "octa_edge": [0.5, 0.0, 0.0], # 辺心 (八面体)
    }
    # bcc/B2 ベース
    interstitial_sites_bcc = {
        "octa_face": [0.5, 0.5, 0.0], # 面心 (八面体)
        "tetra_face": [0.5, 0.25, 0.0], # 1/4 (四面体)
    }

    log(f"Generating defects based on {len(base_unit_cells)} bulk prototypes...", level="DEBUG")

    for unit_cell, base_name in base_unit_cells:
        try:
            atoms_sc = ase_make_supercell(unit_cell, P_matrix)
            if atoms_sc is None or len(atoms_sc) == 0:
                continue
            
            sc_name = f"{base_name}_sc222"
            
            # --- 1. 原子空孔 (Vacancy) の生成 ---
            symbols_in_sc = atoms_sc.get_chemical_symbols()
            indices_by_species: Dict[str, List[int]] = defaultdict(list)
            for i, sym in enumerate(symbols_in_sc):
                indices_by_species[sym].append(i)

            for species in species_list:
                if species in indices_by_species:
                    # その元素のサイトからランダムに1つ選ぶ
                    idx_to_remove = random.choice(indices_by_species[species])
                    
                    atoms_vac = atoms_sc.copy()
                    del atoms_vac[idx_to_remove] # 原子を削除
                    
                    vac_name = f"{sc_name}_vac_{species}"
                    log(f"DEBUG: Generated vacancy: {vac_name}", level="DEBUG")
                    yield atoms_vac, vac_name

            # --- 2. 格子間原子 (Interstitial) の生成 ---
            
            # ベース構造 (L12, L21, B2) に応じて格子間サイトを選択
            if "B2" in base_name:
                sites_to_try = interstitial_sites_bcc
            else: # L12, L21 は fcc ベース
                sites_to_try = interstitial_sites_fcc

            for site_name, frac_coords in sites_to_try.items():
                for species in species_list: # Al, Fe, Pt をそれぞれ挿入
                    atoms_int = atoms_sc.copy()
                    
                    # 分数座標をデカルト座標に変換
                    cart_pos = atoms_int.cell.cartesian_positions(frac_coords)
                    
                    atoms_int.append(species) # 原子を追加
                    atoms_int.positions[-1] = cart_pos # 座標を設定
                    
                    int_name = f"{sc_name}_int_{species}_{site_name}"
                    log(f"DEBUG: Generated interstitial: {int_name}", level="DEBUG")
                    yield atoms_int, int_name

        except Exception as e_sc:
            log(f"WARN: Failed processing defects for {base_name}: {e_sc}", level="WARN")
            continue
# ★★★★★【新規追加ここまで】★★★★★

# ★★★★★【ここから新規追加 (generate_random_alloy_candidates)】★★★★★
def generate_random_alloy_candidates(species_list: List[str]):
    """
    18) 高度な合金モデル (SQS / ランダム合金)
    fcc, bcc などのスーパーセルを作成し、原子をランダムに配置することで
    不規則固溶体（ランダム合金）を模倣する。
    (ASE の ase.build.sqs は mcsqs (ATAT) が必要であり不安定なため、
     ここではスーパーセル内のシャッフルで代用する)
    """
    log("Generating candidates (Random Alloy Models)...", level="DEBUG")
    
    if len(species_list) < 2:
        log("DEBUG: Skipping random_alloy generation, requires at least 2 species.", level="DEBUG")
        return

    # 格子定数の試行回数を減らす
    lattice_steps_small = max(1, int(hdnnp_config.SURROGATE_DESIGN_LATTICE_STEPS // 3))
    lattice_constants_fcc = np.linspace(3.5, 4.5, lattice_steps_small)
    lattice_constants_bcc = np.linspace(2.8, 3.5, lattice_steps_small)

    # スーパーセル行列 (3x3x3)
    P_matrix = [[3, 0, 0], [0, 3, 0], [0, 0, 3]] # 3x3x3 = 27 atoms
    
    base_structures = []
    # fcc (3x3x3 = 27 * 4 = 108 atoms)
    for a in lattice_constants_fcc:
        try:
            atoms_fcc = bulk('Al', 'fcc', a=a, cubic=True) # プレースホルダ
            atoms_sc = ase_make_supercell(atoms_fcc, P_matrix)
            base_structures.append((atoms_sc, f"fcc_a{a:.2f}_sc333"))
        except Exception: continue
    
    # bcc (3x3x3 = 27 * 2 = 54 atoms)
    for a in lattice_constants_bcc:
        try:
            atoms_bcc = bulk('Al', 'bcc', a=a, cubic=True) # プレースホルダ
            atoms_sc = ase_make_supercell(atoms_bcc, P_matrix)
            base_structures.append((atoms_sc, f"bcc_a{a:.2f}_sc333"))
        except Exception: continue

    log(f"Generating random alloys based on {len(base_structures)} base supercells...", level="DEBUG")

    # 試行する組成
    compositions_to_try = []
    
    # 1. 二元系 (50/50)
    for (el1, el2) in combinations(species_list, 2):
        compositions_to_try.append({el1: 0.5, el2: 0.5})

    # 2. 三元系 (33/33/33)
    if len(species_list) >= 3:
        for (el1, el2, el3) in combinations(species_list, 3):
            compositions_to_try.append({el1: 0.334, el2: 0.333, el3: 0.333})

    # ベース構造と組成を組み合わせてシャッフル
    for base_atoms, base_name in base_structures:
        n_atoms = len(base_atoms)
        
        for comp_map in compositions_to_try:
            atoms_alloy = base_atoms.copy()
            new_symbols = []
            n_added = 0
            
            comp_str = "_".join(f"{el}{frac*100:.0f}" for el, frac in comp_map.items())

            try:
                # 組成に基づいてシンボルリストを作成
                for el, frac in comp_map.items():
                    n_el = int(np.round(n_atoms * frac))
                    new_symbols.extend([el] * n_el)
                    n_added += n_el

                # 端数処理 (最後の元素で埋める)
                if n_added < n_atoms:
                    last_el = list(comp_map.keys())[-1]
                    new_symbols.extend([last_el] * (n_atoms - n_added))
                
                # 多すぎる場合は切り捨てる
                new_symbols = new_symbols[:n_atoms]
                
                if len(new_symbols) != n_atoms:
                    log(f"WARN: Symbol list length mismatch for {comp_str} (expected {n_atoms}, got {len(new_symbols)}). Skipping.", level="WARN")
                    continue

                # ★ ランダム合金化 ★
                np.random.shuffle(new_symbols)
                atoms_alloy.set_chemical_symbols(new_symbols)
                
                alloy_name = f"{base_name}_random_alloy_{comp_str}"
                log(f"DEBUG: Generated random alloy: {alloy_name}", level="DEBUG")
                yield atoms_alloy, alloy_name

            except Exception as e_alloy:
                log(f"WARN: Failed to create random alloy {base_name} {comp_str}: {e_alloy}", level="WARN")
                continue
# ★★★★★【新規追加ここまで】★★★★★

def generate_orthorhombic_candidates(species_list: List[str]):
    """7) 代表的な斜方晶系プロトタイプ構造"""
    # [修正] 格子定数の範囲と刻み数をconfigから使用
    n_steps_ortho = max(1, int(lattice_steps // 2)) # 多すぎないように調整
    lattice_constants_a = np.linspace(3.0, 7.0, n_steps_ortho)
    lattice_constants_b = np.linspace(3.0, 7.0, n_steps_ortho)
    lattice_constants_c = np.linspace(3.0, 7.0, n_steps_ortho)
    log("Generating candidates (Orthorhombic Prototypes)...", level="DEBUG")
    if len(species_list) < 1: return

    for element, a, b, c in product(species_list, lattice_constants_a, lattice_constants_b, lattice_constants_c):
        name = f"{element}_alphaU_a{a:.2f}_b{b:.2f}_c{c:.2f}"; log(f"DEBUG: Trying Orthorhombic alpha-U: {name}", level="DEBUG")
        try:
            atoms = ase_crystal(element, basis=[(0, 0.105, 0.25)], spacegroup=63, cellpar=[a, b, c, 90, 90, 90], onduplicates='warn')
            if atoms and len(atoms) > 0: yield atoms, name; log(f"DEBUG: Generated alpha-U: {name}", level="DEBUG")
        except Exception as e: log(f"WARN: Failed generating alpha-U {name}: {e}", level="WARN")

    if len(species_list) >= 2:
        y_coords = np.linspace(0.1, 0.4, max(2, n_steps_ortho // 2))
        for (el1, el2), a, b, c, y1, y2 in product(permutations(species_list, 2), lattice_constants_a, lattice_constants_b, lattice_constants_c, y_coords, y_coords):
            if abs(y1 - y2) < 0.05: continue
            name = f"{el1}{el2}_CrB_a{a:.2f}_b{b:.2f}_c{c:.2f}_y{y1:.2f}_{y2:.2f}"; log(f"DEBUG: Trying Orthorhombic CrB: {name}", level="DEBUG")
            try:
                atoms = ase_crystal([el1, el2], basis=[(0, y1, 0.25), (0, y2, 0.25)], spacegroup=63, cellpar=[a, b, c, 90, 90, 90], onduplicates='warn')
                if atoms and len(atoms) > 0: yield atoms, name; log(f"DEBUG: Generated CrB: {name}", level="DEBUG")
            except Exception as e: log(f"WARN: Failed generating CrB {name}: {e}", level="WARN")

def generate_ternary_fcc_derivates(species_list: List[str]):
    """8) fcc 派生の三元秩序相 (L1₂, L1₀ 拡張) (ASEバージョン依存回避)"""
    # [修正] 格子定数とc/a比の刻み数をconfigから使用
    lattice_constants = np.linspace(3.5, 5.0, lattice_steps)
    ca_ratios = np.linspace(0.9, 1.2, ca_ratio_steps)
    log("Generating candidates (Ternary FCC derivatives L12/L10)...", level="DEBUG")
    if len(species_list) < 3: return

    for (el_maj, el_min1, el_min2), a in product(permutations(species_list, 3), lattice_constants):
        try:
            name_base = f"{el_maj}3{el_min1}_L12_a{a:.2f}"; 
            
            # --- (ASEバージョン依存回避の ase_crystal 使用は変更なし) ---
            unit_cell = ase_crystal(
                [el_min1, el_maj], # 1つの方(el_min1)を 1a サイトに、3つの方(el_maj)を 3c サイトに
                basis=[(0, 0, 0), (0.5, 0.5, 0)],
                spacegroup=221,
                cellpar=[a, a, a, 90, 90, 90],
                primitive_cell=False, onduplicates='warn'
            )
            if unit_cell and len(unit_cell) == 4:
                unit_cell.set_chemical_symbols([el_min1] * 1 + [el_maj] * 3) # Maj3Min1
            # --- ▲▲▲ 修正ここまで ▲▲▲

            if unit_cell and len(unit_cell) == 4:
                 # (ユニットセルでの置換は変更なし)
                 atoms_A_doped = unit_cell.copy(); a_sites = [i for i, sym in enumerate(unit_cell.get_chemical_symbols()) if sym == el_maj]
                 if a_sites: atoms_A_doped[a_sites[0]].symbol = el_min2; name = f"{name_base}_dopedA_{el_min2}"; log(f"DEBUG: Trying L12 derived: {name}", level="DEBUG"); yield atoms_A_doped, name; log(f"DEBUG: Generated L12 derived: {name}", level="DEBUG")
                 atoms_B_doped = unit_cell.copy(); b_sites = [i for i, sym in enumerate(unit_cell.get_chemical_symbols()) if sym == el_min1]
                 if b_sites: atoms_B_doped[b_sites[0]].symbol = el_min2; name = f"{name_base}_dopedB_{el_min2}"; log(f"DEBUG: Trying L12 derived: {name}", level="DEBUG"); yield atoms_B_doped, name; log(f"DEBUG: Generated L12 derived: {name}", level="DEBUG")
                 
                 sc_matrix = [[2,0,0],[0,2,0],[0,0,2]]; super_cell = ase_make_supercell(unit_cell, sc_matrix)

                 # --- ▼▼▼ 改良点 3: スーパーセルでのドープサイトを増やす ▼▼▼
                 if super_cell and len(super_cell) == 32:
                    indices_maj_sc = [i for i, sym in enumerate(super_cell.symbols) if sym == el_maj]
                    indices_min_sc = [i for i, sym in enumerate(super_cell.symbols) if sym == el_min1]

                    # 1. 多数派サイト (el_maj) をドープ
                    if indices_maj_sc:
                        atoms_sc_doped_maj = super_cell.copy()
                        atoms_sc_doped_maj[random.choice(indices_maj_sc)].symbol = el_min2
                        name_maj = f"{name_base}_sc222_dopedMaj_{el_min2}"
                        log(f"DEBUG: Trying L12 supercell (Maj): {name_maj}", level="DEBUG")
                        yield atoms_sc_doped_maj, name_maj
                        log(f"DEBUG: Generated L12 supercell (Maj): {name_maj}", level="DEBUG")

                    # 2. 少数派サイト (el_min1) をドープ (従来の挙動に近い)
                    if indices_min_sc:
                        atoms_sc_doped_min = super_cell.copy()
                        atoms_sc_doped_min[random.choice(indices_min_sc)].symbol = el_min2
                        name_min = f"{name_base}_sc222_dopedMin_{el_min2}"
                        log(f"DEBUG: Trying L12 supercell (Min): {name_min}", level="DEBUG")
                        yield atoms_sc_doped_min, name_min
                        log(f"DEBUG: Generated L12 supercell (Min): {name_min}", level="DEBUG")
                 # --- ▲▲▲ 改良点 3 ここまで ▲▲▲

        except ValueError as ve:
             if "Unknown structure: L12" in str(ve): log(f"DEBUG: bulk skip L12 base", level="DEBUG")
             else: log(f"WARN: Failed L12 ternary base {el_maj}3{el_min1} a={a:.2f}: {ve}", level="WARN")
        except Exception as e: log(f"WARN: Failed L12 ternary {el_maj}3{el_min1} a={a:.2f}: {e}", level="WARN")
        
        for ca_ratio in ca_ratios:
            try:
                name_base = f"{el_maj}{el_min1}_L10_a{a:.2f}_ca{ca_ratio:.2f}"; 
                
                # --- (L10 の ase_crystal 使用は変更なし) ---
                unit_cell = ase_crystal(
                    [el_maj, el_min1],
                    basis=[(0, 0, 0), (0.5, 0.5, 0.5)],
                    spacegroup=123, 
                    cellpar=[a, a, a * ca_ratio, 90, 90, 90],
                    onduplicates='warn', primitive_cell=False
                )
                if unit_cell and len(unit_cell) == 2:
                    unit_cell.set_chemical_symbols([el_maj, el_min1])
                # --- ▲▲▲ 修正ここまで ▲▲▲

                if unit_cell and len(unit_cell) >= 2: 
                     atoms_A_doped = unit_cell.copy(); a_sites = [i for i, sym in enumerate(unit_cell.get_chemical_symbols()) if sym == el_maj]
                     if a_sites: atoms_A_doped[a_sites[0]].symbol = el_min2; name = f"{name_base}_dopedA_{el_min2}"; log(f"DEBUG: Trying L10 derived: {name}", level="DEBUG"); yield atoms_A_doped, name; log(f"DEBUG: Generated L10 derived: {name}", level="DEBUG")
                     atoms_B_doped = unit_cell.copy(); b_sites = [i for i, sym in enumerate(unit_cell.get_chemical_symbols()) if sym == el_min1]
                     if b_sites: atoms_B_doped[b_sites[0]].symbol = el_min2; name = f"{name_base}_dopedB_{el_min2}"; log(f"DEBUG: Trying L10 derived: {name}", level="DEBUG"); yield atoms_B_doped, name; log(f"DEBUG: Generated L10 derived: {name}", level="DEBUG")
            except ValueError as ve:
                 if "Unknown structure: L10" in str(ve): log(f"DEBUG: bulk skip L10 base", level="DEBUG")
                 else: log(f"WARN: Failed L10 ternary base {el_maj}{el_min1} a={a:.2f}, ca={ca_ratio:.2f}: {ve}", level="WARN")
            except Exception as e: log(f"WARN: Failed L10 ternary {el_maj}{el_min1} a={a:.2f}, ca={ca_ratio:.2f}: {e}", level="WARN")

def generate_ternary_b2_derivates(species_list: List[str]):
    """9) B2/DO₃/B32 派生の三元秩序相"""
    # [修正] 格子定数とc/a比の刻み数をconfigから使用
    lattice_constants_b2 = np.linspace(2.8, 3.5, lattice_steps)
    lattice_constants_do3 = np.linspace(5.5, 6.5, lattice_steps)
    ca_ratios = np.linspace(0.9, 1.2, ca_ratio_steps)
    log("Generating candidates (Ternary B2/DO3 derivatives)...", level="DEBUG")
    if len(species_list) < 3: return

    for (el1, el2, el3), a in product(permutations(species_list, 3), lattice_constants_b2):
        for ca_ratio in ca_ratios:
             try:
                 name_base = f"{el1}{el2}_B2_a{a:.2f}_ca{ca_ratio:.2f}"
                 atoms = BodyCenteredCubic(symbol=el1, latticeconstant=a); atoms.set_chemical_symbols([el1, el2])
                 cell_new = atoms.cell.copy(); cell_new[2, 2] *= ca_ratio; atoms.set_cell(cell_new, scale_atoms=True)
                 if atoms and len(atoms) == 2:
                     atoms_corner_doped = atoms.copy(); corner_sites = [i for i, sym in enumerate(atoms.get_chemical_symbols()) if sym == el1]
                     if corner_sites: atoms_corner_doped[corner_sites[0]].symbol = el3; name = f"{name_base}_dopedCorner_{el3}"; log(f"DEBUG: Trying B2 derived: {name}", level="DEBUG"); yield atoms_corner_doped, name; log(f"DEBUG: Generated B2 derived: {name}", level="DEBUG")
                     atoms_center_doped = atoms.copy(); center_sites = [i for i, sym in enumerate(atoms.get_chemical_symbols()) if sym == el2]
                     if center_sites: atoms_center_doped[center_sites[0]].symbol = el3; name = f"{name_base}_dopedCenter_{el3}"; log(f"DEBUG: Trying B2 derived: {name}", level="DEBUG"); yield atoms_center_doped, name; log(f"DEBUG: Generated B2 derived: {name}", level="DEBUG")
             except Exception as e: log(f"WARN: Failed B2 ternary {el1}{el2} a={a:.2f}, ca={ca_ratio:.2f}: {e}", level="WARN")

    for (el_maj, el_min, el_dopant), a in product(permutations(species_list, 3), lattice_constants_do3):
        try:
            formula = f"{el_maj}3{el_min}"; name_base = f"{formula}_DO3_a{a:.2f}"; log(f"DEBUG: Trying DO3 base: {name_base}", level="DEBUG")
            atoms = ase_crystal([el_maj, el_min], basis=[(0.25, 0.25, 0.25), (0, 0, 0)], spacegroup=225, cellpar=[a, a, a, 90, 90, 90], primitive_cell=False, onduplicates='warn')
            if atoms and len(atoms) == 16:
                 atoms.set_chemical_symbols([el_maj]*12 + [el_min]*4); log(f"DEBUG: Generated DO3 base {name_base}", level="DEBUG")
                 atoms_maj_doped = atoms.copy(); maj_sites = [i for i, sym in enumerate(atoms.get_chemical_symbols()) if sym == el_maj]
                 if maj_sites: atoms_maj_doped[maj_sites[0]].symbol = el_dopant; name = f"{name_base}_dopedMaj_{el_dopant}"; log(f"DEBUG: Trying DO3 derived: {name}", level="DEBUG"); yield atoms_maj_doped, name; log(f"DEBUG: Generated DO3 derived: {name}", level="DEBUG")
                 atoms_min_doped = atoms.copy(); min_sites = [i for i, sym in enumerate(atoms.get_chemical_symbols()) if sym == el_min]
                 if min_sites: atoms_min_doped[min_sites[0]].symbol = el_dopant; name = f"{name_base}_dopedMin_{el_dopant}"; log(f"DEBUG: Trying DO3 derived: {name}", level="DEBUG"); yield atoms_min_doped, name; log(f"DEBUG: Generated DO3 derived: {name}", level="DEBUG")
            else: log(f"DEBUG: Failed DO3 base {name_base}", level="DEBUG")
        except Exception as e: log(f"WARN: Failed generating DO3 ternary for {formula} a={a:.2f}: {e}", level="WARN")

def generate_ternary_hexagonal_derivates(species_list: List[str]):
    """10) 六方晶由来 (DO₁₉, NiAs 派生) の三元化"""
    # [修正] 格子定数とc/a比の刻み数をconfigから使用
    lattice_constants_a = np.linspace(2.5, 4.0, lattice_steps)
    ca_ratios = np.linspace(1.2, 1.8, ca_ratio_steps)
    log("Generating candidates (Ternary Hexagonal derivatives)...", level="DEBUG")
    if len(species_list) < 3: return

    for (el_maj, el_min1, el_min2), a, ca_ratio in product(permutations(species_list, 3), lattice_constants_a, ca_ratios):
         c = a * ca_ratio
         try:
             formula = f"{el_maj}3{el_min1}"; name_base = f"{formula}_DO19_a{a:.2f}_ca{ca_ratio:.2f}"; log(f"DEBUG: Trying DO19 base: {name_base}", level="DEBUG")
             atoms = ase_crystal([el_maj, el_min1], basis=[(0.833, 0.667, 0.25), (0.333, 0.667, 0.75)], spacegroup=194, cellpar=[a, a, c, 90, 90, 120], primitive_cell=False, onduplicates='warn')
             if atoms and len(atoms) == 8:
                  atoms.set_chemical_symbols([el_maj]*6 + [el_min1]*2); log(f"DEBUG: Generated DO19 base {name_base}", level="DEBUG")
                  atoms_maj_doped = atoms.copy(); atoms_maj_doped[0].symbol = el_min2; name = f"{name_base}_dopedMaj_{el_min2}"; log(f"DEBUG: Trying DO19 derived: {name}", level="DEBUG"); yield atoms_maj_doped, name; log(f"DEBUG: Generated DO19 derived: {name}", level="DEBUG")
             else: log(f"DEBUG: Failed DO19 base {name_base}", level="DEBUG")
         except Exception as e: log(f"WARN: Failed generating DO19 ternary for {formula} a={a:.2f}, ca={ca_ratio:.2f}: {e}", level="WARN")
         try:
             name_base = f"{el_maj}{el_min1}_NiAs_a{a:.2f}_ca{ca_ratio:.2f}"; log(f"DEBUG: Trying NiAs base: {name_base}", level="DEBUG")
             atoms = ase_crystal([el_maj, el_min1], basis=[(0, 0, 0), (1/3, 2/3, 1/4)], spacegroup=194, cellpar=[a, a, c, 90, 90, 120], onduplicates='warn')
             if atoms and (len(atoms) == 2 or len(atoms) == 4) :
                 if len(atoms) == 4: atoms.set_chemical_symbols([el_maj]*2 + [el_min1]*2)
                 else: atoms.set_chemical_symbols([el_maj, el_min1])
                 log(f"DEBUG: Generated NiAs base {name_base}", level="DEBUG")
                 atoms_doped = atoms.copy(); atoms_doped[0].symbol = el_min2; name = f"{name_base}_doped_{el_min2}"; log(f"DEBUG: Trying NiAs derived: {name}", level="DEBUG"); yield atoms_doped, name; log(f"DEBUG: Generated NiAs derived: {name}", level="DEBUG")
             else: log(f"DEBUG: Failed NiAs base {name_base}", level="DEBUG")
         except Exception as e: log(f"WARN: Failed generating NiAs ternary for {el_maj}{el_min1} a={a:.2f}, ca={ca_ratio:.2f}: {e}", level="WARN")

def generate_perovskite_analogues(species_list: List[str]):
    """11) (反)ペロブスカイト型 金属類推構造"""
    # [修正] 格子定数の範囲と刻み数をconfigから使用
    lattice_constants = np.linspace(3.2, 4.2, lattice_steps)
    log("Generating candidates ((Anti-)Perovskite Metallic Analogues)...", level="DEBUG")
    if len(species_list) < 3: return

    for (elA, elB, elX), a in product(permutations(species_list, 3), lattice_constants):
        try:
            name = f"{elA}3{elB}_AntiPerovskite_a{a:.2f}"; log(f"DEBUG: Trying Anti-Perovskite analogue: {name}", level="DEBUG")
            atoms = ase_crystal([elA, elB], basis=[(0.5, 0.5, 0), (0, 0, 0)], spacegroup=221, cellpar=[a, a, a, 90, 90, 90], primitive_cell=False, onduplicates='warn')
            if atoms and len(atoms) == 4: atoms.set_chemical_symbols([elA]*3 + [elB]*1); log(f"DEBUG: Generated Anti-Perovskite: {name}", level="DEBUG"); yield atoms, name
            else: log(f"DEBUG: Failed Anti-Perovskite {name}", level="DEBUG")
        except Exception as e: log(f"WARN: Failed Anti-Perovskite analogue {name}: {e}", level="WARN")
        try:
            name = f"{elA}{elB}3_Perovskite_a{a:.2f}"; log(f"DEBUG: Trying Perovskite analogue: {name}", level="DEBUG")
            atoms = ase_crystal([elA, elB], basis=[(0, 0, 0), (0.5, 0.5, 0)], spacegroup=221, cellpar=[a, a, a, 90, 90, 90], primitive_cell=False, onduplicates='warn')
            if atoms and len(atoms) == 4: atoms.set_chemical_symbols([elA]*1 + [elB]*3); log(f"DEBUG: Generated Perovskite analogue: {name}", level="DEBUG"); yield atoms, name
            else: log(f"DEBUG: Failed Perovskite analogue {name}", level="DEBUG")
        except Exception as e: log(f"WARN: Failed Perovskite analogue {name}: {e}", level="WARN")

def generate_ternary_laves_candidates(species_list: List[str]):
    """12) ラーベス相 (C14/C15) の三元化"""
    # [修正] 格子定数の範囲と刻み数をconfigから使用
    lattice_constants = np.linspace(4.0, 8.0, lattice_steps)
    log("Generating candidates (Ternary Laves Phases, AB2 derived)...", level="DEBUG")
    if len(species_list) < 3: return

    for (elA, elB, elC), a in product(permutations(species_list, 3), lattice_constants):
        try:
            stoich_base = f'{elA}{elB}2'; name_base = f"{stoich_base}_C15_a{a:.2f}"; log(f"DEBUG: Trying C15 base: {name_base}", level="DEBUG")
            atoms = bulk(stoich_base, 'C15', a=a)
            if atoms and len(atoms) >= 8: 
                 log(f"DEBUG: Generated C15 base {name_base}", level="DEBUG")
                 atoms_doped = atoms.copy(); b_sites = [i for i, sym in enumerate(atoms.get_chemical_symbols()) if sym == elB]
                 if b_sites: atoms_doped[b_sites[0]].symbol = elC; name = f"{elA}{elB}{elC}_C15derived_a{a:.2f}"; log(f"DEBUG: Trying C15 derived: {name}", level="DEBUG"); yield atoms_doped, name; log(f"DEBUG: Generated C15 derived: {name}", level="DEBUG")
            else: log(f"DEBUG: Failed C15 base {name_base}", level="DEBUG")
        except ValueError as ve:
             if "Unknown structure: C15" in str(ve): log(f"DEBUG: bulk skip C15 base", level="DEBUG")
             else: log(f"WARN: Failed C15 ternary base {stoich_base} a={a:.2f}: {ve}", level="WARN")
        except Exception as e: log(f"WARN: Failed generating C15 ternary {stoich_base} a={a:.2f}: {e}", level="WARN")
        try:
            # [修正] c/a比の刻みを使用
            stoich_base = f'{elA}{elB}2'; ca_ratio = np.linspace(1.6, 1.7, ca_ratio_steps)[len(np.linspace(1.6, 1.7, ca_ratio_steps))//2]; 
            name_base = f"{stoich_base}_C14_a{a:.2f}_ca{ca_ratio:.2f}"; log(f"DEBUG: Trying C14 base: {name_base}", level="DEBUG")
            atoms = bulk(stoich_base, 'C14', a=a, c=a*ca_ratio)
            if atoms and len(atoms) >= 6: 
                 log(f"DEBUG: Generated C14 base {name_base}", level="DEBUG")
                 atoms_doped = atoms.copy(); b_sites = [i for i, sym in enumerate(atoms.get_chemical_symbols()) if sym == elB]
                 if b_sites: atoms_doped[b_sites[0]].symbol = elC; name = f"{elA}{elB}{elC}_C14derived_a{a:.2f}_ca{ca_ratio:.2f}"; log(f"DEBUG: Trying C14 derived: {name}", level="DEBUG"); yield atoms_doped, name; log(f"DEBUG: Generated C14 derived: {name}", level="DEBUG")
            else: log(f"DEBUG: Failed C14 base {name_base}", level="DEBUG")
        except ValueError as ve:
             if "Unknown structure: C14" in str(ve): log(f"DEBUG: bulk skip C14 base", level="DEBUG")
             else: log(f"WARN: Failed C14 ternary base {stoich_base} a={a:.2f}: {ve}", level="WARN")
        except Exception as e: log(f"WARN: Failed generating C14 ternary {stoich_base} a={a:.2f}: {e}", level="WARN")

# --- ▼▼▼ 修正版 (2): ワーカー関数 (angle_weight をタプルに追加) ▼▼▼ ---
def worker_process_candidate(args_tuple: Tuple[Atoms, str, Dict, Optional[Set[str]], bool, float]) -> Optional[Tuple[float, str, Atoms, List[str]]]:
    """
    (関数内容は変更なし、コメント省略)
    """
    # --- ▼▼▼ 修正点 ▼▼▼ ---
    atoms, name, target_motifs, required_elements, perform_relaxation, angle_weight = args_tuple # angle_weight をアンパック
    # --- ▲▲▲ 修正点 ▲▲▲ ---
    warnings = [] 

    if not atoms or len(atoms) == 0:
        return None 

    structure_elements = set(atoms.get_chemical_symbols())
    if required_elements is not None:
        missing_elements = required_elements - structure_elements
        if missing_elements:
            return None 

    relaxed_atoms = atoms.copy()
    relaxation_successful = True

    if perform_relaxation:
        try:
            compatible_elements = all(el in atomic_numbers and atomic_numbers[el] in covalent_radii for el in structure_elements)
            if compatible_elements:
                relaxed_atoms.calc = LennardJones()
                uf = ExpCellFilter(relaxed_atoms)
                opt_logfile = io.StringIO() 
                opt = BFGS(uf, logfile=opt_logfile)
                opt.run(fmax=0.8, steps=50) 
        except Exception as e_relax:
            warnings.append(f"LJ relaxation failed for {name}: {str(e_relax)}. Scoring unrelaxed structure.")
            relaxed_atoms = atoms 
            relaxation_successful = False

    try:
        # --- ▼▼▼ 修正点 ▼▼▼ ---
        score = score_structure(relaxed_atoms, target_motifs, name, angle_weight) # angle_weight を渡す
        # --- ▲▲▲ 修正点 ▲▲▲ ---
        return score, name, relaxed_atoms, warnings
    except Exception as e_score:
        warnings.append(f"Scoring failed for {name}: {str(e_score)}. Relaxation success: {relaxation_successful}")
        return None 
# --- ▲▲▲ ワーカー関数ここまで ▲▲▲ ---

def main():
    parser = argparse.ArgumentParser(description="Design surrogate structures to match key motifs.")
    parser.add_argument('--checkpoint-dir', '-c', type=Path, required=True, help="Path to the experiment's checkpoint directory containing key_motifs.json.")
    parser.add_argument('--parallel', action='store_true', help="Enable parallel processing for template scoring.")
    parser.add_argument('--no-relax', action='store_true', help="Skip LJ relaxation step during template scoring.")
    args = parser.parse_args()

    score_log_path = args.checkpoint_dir / "template_scores.log"
    saved_files_count = 0

    try:
        score_log_path.parent.mkdir(parents=True, exist_ok=True)
        with io.open(score_log_path, 'w', encoding='utf-8') as score_log_file_handle:
            log(f"Logging all template scores to: {score_log_path}", file_handle=score_log_file_handle)
            log("Using scoring function 'score_structure' based on the formula:", file_handle=score_log_file_handle)
            log("  Score(S) = [ (Σ_{dist} C(m_d) * S(m_d)) + (Σ_{ang} C(m_a) * S(m_a)) * W_angle ] / N_atoms - Penalties", file_handle=score_log_file_handle)

            # --- ▼▼▼ 修正箇所 (環境変数によるジェネレータ制御) ▼▼▼ ---
            log("Loading configuration and checking generator overrides...", "INFO", file_handle=score_log_file_handle)
            
            # config.py からデフォルトのジェネレータ設定を読み込む
            enabled_generators_map = hdnnp_config.SURROGATE_GENERATORS_ENABLED.copy()
            
            # 環境変数 (sh スクリプト側) から設定を上書き
            overridden_generators = []
            for key in enabled_generators_map.keys():
                env_var = f"HDNNP_GEN_{key.upper()}"
                env_val = os.getenv(env_var)
                
                if env_val is not None:
                    # 'true'/'1' (有効) or 'false'/'0' (無効) で判定
                    if env_val.lower() in ['true', '1']:
                        enabled_generators_map[key] = True
                        overridden_generators.append(f"{key}=True")
                    elif env_val.lower() in ['false', '0']:
                        enabled_generators_map[key] = False
                        overridden_generators.append(f"{key}=False")
                    else:
                        log(f"Ignoring invalid env var {env_var}='{env_val}'. Use 'true' or 'false'.", "WARN", file_handle=score_log_file_handle)

            if overridden_generators:
                log(f"Overridden generators via environment variables: {', '.join(overridden_generators)}", "WARN", file_handle=score_log_file_handle)
            # --- ▲▲▲ 修正箇所 ▲▲▲ ---


            # --- 設定とモチーフの読み込み ---
            key_motifs_path = args.checkpoint_dir / "key_motifs.json"
            output_dir = args.checkpoint_dir / "dft_candidates"
            output_dir.mkdir(parents=True, exist_ok=True)
            if not key_motifs_path.exists(): raise FileNotFoundError(f"key_motifs.json not found in '{args.checkpoint_dir}'. Run extract_key_motifs.py first.")
            with open(key_motifs_path, 'r', encoding='utf-8') as f: target_motifs = json.load(f)

            config_used_path = args.checkpoint_dir / "config_used.json"
            if not config_used_path.exists(): raise FileNotFoundError(f"config_used.json not found in '{args.checkpoint_dir}'.")
            with open(config_used_path, 'r', encoding='utf-8') as f: config_data = json.load(f)
            SPECIES = config_data.get('SPECIES', [])
            if not SPECIES: raise ValueError("SPECIES not defined in config_used.json.")
            log(f"Target species from config: {SPECIES}", "INFO", file_handle=score_log_file_handle)

            # モチーフから必須元素を特定
            required_elements = set()
            for motif in target_motifs.get("target_distances", []): required_elements.update(motif["pair"].split('-'))
            for motif in target_motifs.get("target_angles", []): required_elements.update(motif["triplet"].replace('(','').replace(')','').split('-'))
            log(f"Required elements based on key motifs: {required_elements}", "INFO", file_handle=score_log_file_handle)

            
            # --- ANGLE_WEIGHT の動的計算 (変更なし) ---
            log("Calculating dynamic ANGLE_WEIGHT...", "INFO", file_handle=score_log_file_handle)
            
            target_distances = target_motifs.get("target_distances", [])
            target_angles = target_motifs.get("target_angles", [])

            max_dist_score = 0.0
            if target_distances:
                max_dist_score = max(m.get('score', 0) for m in target_distances)

            max_angle_score = 0.0
            if target_angles:
                max_angle_score = max(m.get('score', 0) for m in target_angles)

            angle_weight = 1.0 
            DEFAULT_HIGH_ANGLE_WEIGHT = 1.0 # 角度モチーフを優先する場合のデフォルト重み
            
            if max_angle_score > 1e-9: 
                if max_dist_score > 1e-9:#従来通り、距離と角度の最大スコア比で重みを
                    angle_weight = max_dist_score / max_angle_score
                    log(f"Dynamic ANGLE_WEIGHT set to: {angle_weight:.2f} (MaxDistScore={max_dist_score:.4f} / MaxAngleScore={max_angle_score:.4f})", "INFO", file_handle=score_log_file_handle)
                else:
                    log(f"Max distance score is zero. Prioritizing angle motifs (MaxAngleScore={max_angle_score:.4f}).", "WARN", file_handle=score_log_file_handle)
                    angle_weight = DEFAULT_HIGH_ANGLE_WEIGHT 
                    log(f"Dynamic ANGLE_WEIGHT set to fallback value: {angle_weight:.2f}", "INFO", file_handle=score_log_file_handle)
            else:
                log("Both max distance and angle scores are zero. Using ANGLE_WEIGHT = 1.0.", "INFO", file_handle=score_log_file_handle)
            
            # --- ラットリング設定 (変更なし) ---
            APPLY_RATTLE_TO_ALL = True 
            RATTLE_STRENGTH_MIN = 0.10 
            RATTLE_STRENGTH_MAX = 0.30 
            NUM_RATTLES_PER_STRUCTURE = 2 
            
            if APPLY_RATTLE_TO_ALL:
                log(f"Rattling ENABLED for all generators (N={NUM_RATTLES_PER_STRUCTURE}, Strength={RATTLE_STRENGTH_MIN}-{RATTLE_STRENGTH_MAX}Å)", "INFO", file_handle=score_log_file_handle)
            
            # --- CPU設定 (変更なし) ---
            try:
                cpu_ratio = float(config_data.get('CPU_USAGE_RATIO', 0.8))
                if not (0.0 < cpu_ratio <= 1.0): cpu_ratio = 0.8; log("CPU_USAGE_RATIO out of range. Using 0.8.", level="WARN", file_handle=score_log_file_handle)
                available_cpus = cpu_count()
                num_workers = max(1, math.floor(available_cpus * cpu_ratio))
                log(f"Using {num_workers} worker processes (CPU_USAGE_RATIO={cpu_ratio}, CPUs={available_cpus}).", "INFO", file_handle=score_log_file_handle)
            except Exception as e_cpu: num_workers = 1; log(f"Could not determine CPU count: {e_cpu}. Using 1 worker.", level="WARN", file_handle=score_log_file_handle)

            use_parallel = args.parallel
            perform_relaxation = not args.no_relax
            log(f"Parallel processing: {'Enabled' if use_parallel else 'Disabled'}", "INFO", file_handle=score_log_file_handle)
            log(f"LJ Relaxation: {'Enabled' if perform_relaxation else 'Disabled'}", "INFO", file_handle=score_log_file_handle)

            log("Starting surrogate structure design and search...", file_handle=score_log_file_handle)

            # --- ▼▼▼ 修正箇所 (ジェネレータリストの動的構築) ▼▼▼ ---
            log("Step 1: Building list of enabled crystal template generators...", "INFO", file_handle=score_log_file_handle)
            
            # ジェネレータ名と関数のマッピング
            ALL_GENERATOR_FUNCS = {
                "elemental": generate_elemental_candidates,
                "simple_prototype": generate_simple_prototype_candidates,
                "intermetallic": generate_intermetallic_candidates,
                "specific_ternary": generate_specific_ternary_phases,
                "tcp": generate_tcp_candidates,
                "laves": generate_laves_candidates,
                "doped_alloy": generate_doped_alloy_candidates,
                "orthorhombic": generate_orthorhombic_candidates,
                "ternary_fcc": generate_ternary_fcc_derivates,
                "ternary_b2": generate_ternary_b2_derivates,
                "ternary_hexagonal": generate_ternary_hexagonal_derivates,
                "perovskite": generate_perovskite_analogues,
                # "ternary_laves": generate_ternary_laves_candidates, # (laves と重複するためコメントアウト)
                "strained": generate_strained_candidates,
                "rattled": generate_rattled_candidates, # (提案 3b の関数)
                "surface": generate_surface_candidates, # ★★★★★【追加】★★★★★
                "defect": generate_defect_candidates, # ★★★★★【この行を追加】★★★★★
                "random_alloy": generate_random_alloy_candidates, # ★★★★★【この行を追加】★★★★★
                "strained": generate_strained_candidates, # ★★★★★【この行を追加】★★★★★
            }
            
            candidate_generators = []
            enabled_generator_names = []
            
            for key, enabled in enabled_generators_map.items():
                if enabled:
                    if key in ALL_GENERATOR_FUNCS:
                        candidate_generators.append(ALL_GENERATOR_FUNCS[key])
                        enabled_generator_names.append(key)
                    else:
                        log(f"Generator key '{key}' in config is unknown. Skipping.", "WARN", file_handle=score_log_file_handle)

            log(f"Enabled generators ({len(enabled_generator_names)}): {', '.join(enabled_generator_names)}", "INFO", file_handle=score_log_file_handle)
            
            if not candidate_generators:
                log("No candidate generators are enabled. Stopping.", "ERROR", file_handle=score_log_file_handle)
                sys.exit(1) # 候補が0なので終了
            # --- ▲▲▲ 修正箇所 ▲▲▲ ---

            log("Step 1: Searching all crystal templates...", "INFO", file_handle=score_log_file_handle)

            all_candidates_args = []
            total_generated = 0
            log("  Generating candidate arguments (and applying rattling)...", "INFO", file_handle=score_log_file_handle)
            
            # --- ジェネレータループ (タプルに angle_weight を追加) ---
            for generator_func_ref in candidate_generators:
                generator_name = generator_func_ref.__name__.replace('generate_', '').replace('_candidates', '')
                try:
                    generator_instance = generator_func_ref(SPECIES)
                    count_gen_base = 0
                    count_gen_rattled = 0
                    
                    for atoms, name in generator_instance:
                        if not (atoms and len(atoms) > 0):
                            continue
                        
                        count_gen_base += 1
                        
                        # (1) 元の構造（歪み構造なども含む）をそのまま追加
                        # --- ▼▼▼ 修正点: angle_weight をタプルに追加 ▼▼▼ ---
                        args_tuple_base = (atoms.copy(), name, target_motifs, required_elements, perform_relaxation, angle_weight)
                        # --- ▲▲▲ 修正点 ▲▲▲ ---
                        all_candidates_args.append(args_tuple_base)
                        
                        # (2) ラットリング構造を追加 (strained と rattled 自身は二重にラットリングしない)
                        if APPLY_RATTLE_TO_ALL and generator_name not in ["strained", "rattled"]:
                            for i in range(NUM_RATTLES_PER_STRUCTURE):
                                rattled_atoms = atoms.copy()
                                
                                strength = np.random.uniform(RATTLE_STRENGTH_MIN, RATTLE_STRENGTH_MAX)
                                displacements = (np.random.rand(len(rattled_atoms), 3) - 0.5) * 2.0 * strength
                                rattled_atoms.positions += displacements
                                rattled_atoms.wrap(pbc=True) 
                                
                                rattled_name = f"{name}_rattled_s{strength:.2f}_n{i}"
                                
                                # --- ▼▼▼ 修正点: angle_weight をタプルに追加 ▼▼▼ ---
                                args_tuple_rattled = (rattled_atoms, rattled_name, target_motifs, required_elements, perform_relaxation, angle_weight)
                                # --- ▲▲▲ 修正点 ▲▲▲ ---
                                all_candidates_args.append(args_tuple_rattled)
                                count_gen_rattled += 1
                        
                    total_generated += (count_gen_base + count_gen_rattled)
                    log(f"    Generated {count_gen_base} base + {count_gen_rattled} rattled from {generator_name}", "DEBUG", file_handle=score_log_file_handle)
                
                except Exception as gen_e: log(f"Error during generation for {generator_name}: {gen_e}", "ERROR", file_handle=score_log_file_handle)
            # --- ▲▲▲ 修正箇所 ▲▲▲ ---


            log(f"  Total candidates generated (incl. rattled): {total_generated}. Starting scoring...", "INFO", file_handle=score_log_file_handle)
            score_log_file_handle.flush()

            # --- 並列/逐次処理 (変更なし) ---
            scored_candidates = 0
            processed_results = [] 

            if use_parallel and num_workers > 1 and total_generated > 0:
                # --- 並列処理 ---
                with Pool(processes=num_workers) as pool:
                    results_iterator = pool.imap_unordered(worker_process_candidate, all_candidates_args)
                    for result in tqdm(results_iterator, total=total_generated, desc="Scoring templates (parallel)"):
                        if result is not None:
                             processed_results.append(result)
                             scored_candidates += 1 
                             _, _, _, warnings = result
                             if warnings: [log(f"Worker Warn: {w}", "WARN", score_log_file_handle) for w in warnings]
            else:
                # --- 逐次処理 ---
                for args_tuple in tqdm(all_candidates_args, desc="Scoring templates (sequential)"):
                    result = worker_process_candidate(args_tuple)
                    if result is not None:
                        processed_results.append(result)
                        scored_candidates += 1 
                        _, _, _, warnings = result
                        if warnings: [log(f"Worker Warn: {w}", "WARN", score_log_file_handle) for w in warnings]

            # --- 結果の集計 (Top-N件をログに出力) (変更なし) ---
            log(f"  Finished scoring. Processing {len(processed_results)} valid results...", "INFO", file_handle=score_log_file_handle)
            processed_results.sort(key=lambda x: x[0], reverse=True) 
            log(f"Finished templates. Generated: {total_generated}, Scored (met criteria): {scored_candidates}.", "INFO", file_handle=score_log_file_handle)
            log(f"--- Top {min(len(processed_results), 10)} Template Scores ---", "INFO", file_handle=score_log_file_handle)
            for i, (score, name, _, _) in enumerate(processed_results[:10]):
                log_msg = f"  Rank {i+1}: {name} (Score: {score:.4f})"
                log(log_msg, "INFO", file_handle=score_log_file_handle)
                if i == 0: 
                    log(f"Best template score: {score:.4f} ({name})", "INFO")
            if not processed_results:
                 log("No suitable template structure found.", "WARN", file_handle=score_log_file_handle)

            # --- Step 2: クラスター生成 (変更なし) ---
            log("Step 2: Building cluster... (Skipped as requested)", "INFO", file_handle=score_log_file_handle)

            # --- Step 3: 構造の保存 (多様性を考慮したTop-N選択) ---
            log("Step 3: Saving Top-N candidate structures (with Diversity Filter)...", "INFO", file_handle=score_log_file_handle)
            
            # ▼▼▼ 設定変更: 保存数を増やす ▼▼▼
            NUM_STRUCTURES_TO_SAVE = 10  # 1サイクルあたり最大10個保存
            MAX_PER_SYSTEM_TYPE = 1      # 同じ「組成・構造タイプ」からは最大2つまで (多様性確保)
            # ▲▲▲ 設定変更 ▲▲▲
            
            structures_to_save = []
            seen_types = defaultdict(int) # 構造タイプの出現回数をカウント

            if processed_results:
                # スコア順にソート済み
                log(f"Filtering {len(processed_results)} templates for diversity...", "INFO", file_handle=score_log_file_handle)
                
                rank_counter = 1
                for score, name, relaxed_atoms, _ in processed_results:
                    if len(structures_to_save) >= NUM_STRUCTURES_TO_SAVE:
                        break
                    
                    if score <= -np.inf:
                        continue

                    # --- 多様性フィルタリング ---
                    # 名前から "基本構造タイプ" を推測する簡易ロジック
                    # 例: "Fe3Pt_L12_a3.70_..." -> "Fe3Pt_L12"
                    # 例: "Icosahedron_Al_center_..." -> "Icosahedron_Al_center"
                    
                    # 名前をアンダースコアで分割し、主要な識別子（最初の2-3要素）をキーとする
                    name_parts = name.split('_')
                    if len(name_parts) >= 2:
                        # 多くのジェネレータは "組成_構造名_..." という命名規則
                        system_type = "_".join(name_parts[:2])
                    else:
                        system_type = name

                    # 歪み(strain)やラットリング(rattled)の違いだけの構造が連続するのを防ぐ
                    if seen_types[system_type] >= MAX_PER_SYSTEM_TYPE:
                        continue

                    # 採用
                    seen_types[system_type] += 1
                    structures_to_save.append({
                        "atoms": relaxed_atoms,
                        "name": name,
                        "score": score,
                        "type": "template",
                        "rank": rank_counter
                    })
                    rank_counter += 1

            if not structures_to_save:
                 log("No suitable template structures found to save.", "WARN", file_handle=score_log_file_handle)
            
            else:
                log(f"Attempting to save {len(structures_to_save)} diverse structure(s)...", "INFO", file_handle=score_log_file_handle)
                
                for candidate in structures_to_save:
                    final_atoms = candidate["atoms"]
                    original_name = candidate["name"]
                    structure_type = candidate["type"]
                    score = candidate["score"]
                    rank = candidate["rank"]
                    
                    # ファイル名に使用できない文字を置換
                    safe_name = "".join(c if c.isalnum() or c in ['-', '_'] else '_' for c in original_name)[:120]
                    output_poscar_path = output_dir / f"best_{structure_type}_top{rank}_{safe_name}.poscar"
                    
                    try:
                        # 原子間距離のチェック (ログ出力のみ)
                        all_dists_final = final_atoms.get_all_distances(mic=True)
                        symbols_final = final_atoms.get_chemical_symbols()
                        too_close_final = False
                        # (高速化のため、全ペアではなく最小距離だけチェックしても良いが、ここでは維持)
                        # for i, j in combinations(range(len(final_atoms)), 2): ... (省略)

                        write(output_poscar_path, final_atoms, format='vasp', vasp5=True, sort=True, direct=True)
                        
                        # コンソールに見やすく出力
                        msg = f"  Saved Rank {rank}: {original_name} (Score: {score:.4f})"
                        log(msg, "INFO", file_handle=score_log_file_handle)
                        
                        saved_files_count += 1
                        
                    except Exception as e_write:
                        log(f"Error saving POSCAR for '{structure_type}' {original_name}: {e_write}", level="ERROR", file_handle=score_log_file_handle)

            if saved_files_count == 0:
                log("No POSCAR files saved.", level="ERROR", file_handle=score_log_file_handle)
            else:
                log(f"Successfully saved {saved_files_count} POSCAR file(s). ready for DFT.", "INFO", file_handle=score_log_file_handle)
                # 次のアクション指示
                next_action_msg = f"\n>>>> Next Action: Perform DFT relaxation on these {saved_files_count} structures.\n"
                print(next_action_msg)
                score_log_file_handle.write(next_action_msg)

        log(f"Score log saved to {score_log_path}")

    except (IOError, FileNotFoundError, ValueError) as e_setup:
        log(f"Setup error: {e_setup}", level="ERROR"); sys.exit(1)
    except Exception as e_unexpected:
        log(f"Unexpected error: {e_unexpected}\n{traceback.format_exc()}", level="ERROR"); sys.exit(1)

    if saved_files_count == 0:
         log("Script finished, but no POSCAR files were saved.", level="ERROR"); sys.exit(1)

if __name__ == '__main__':
    main()