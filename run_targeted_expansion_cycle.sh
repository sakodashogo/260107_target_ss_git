#!/bin/bash

# ======================================================================
# run_targeted_expansion_cycle.sh (v9.0 - 最終サイクル制御版)
#
# ターゲット・ドリブンな訓練データ拡張のサイクルを自動実行する統括スクリプト。
#
# 【変更点】
# ・実行時引数ではなく、以下の変数 FINAL_CYCLE_STOP_POINT で最終サイクルの挙動を制御します。
# ・最終サイクル以外は、全工程（Step 1〜9）を実行します。
# ======================================================================

# --- 安全設定 ---
set -euo pipefail

# --- PROJECT_ROOT の定義 ---
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_ROOT="${SCRIPT_DIR}"

# ======================================================================
# --- ユーザー設定: 自動化サイクルの制御 ---
# ======================================================================

MAX_CYCLES=2    # 最大サイクル回数 (従来の安全装置)
RMSE_THRESHOLD=0.001  # 終了閾値 (eV/atom)

# ★★★ 最終サイクル (MAX_CYCLES回目) の終了ポイント設定 ★★★
# 以下のいずれかの値を設定してください:
#   "training"   : HDNNPの学習・推論・プロットまで (Step 1-2) で終了
#   "analysis"   : カバーギャップの特定 (Step 3) で終了
#   "extraction" : キーモチーフの特定 (Step 4) で終了
#   "design"     : 代理構造の設計 (POSCAR生成) (Step 5) で終了
#   "vasp"       : 代理構造のVASP計算 (Step 6) で終了
#   "full"       : 最後まで実行 (抽出・再学習の準備まで行う)

FINAL_CYCLE_STOP_POINT="extraction" 

# ======================================================================

# --- 終了判定用のパラメータ ---
N_ENSEMBLES=1         # アンサンブル数
CONVERGENCE_PATIENCE=3
CONVERGENCE_THRESHOLD=0.01
MOTIF_SCORE_THRESHOLD=0.01

# --- ユーザー設定: VASP実行環境 ---
VASP_CMD="mpirun -np 32 /home/sakoda/vasp/vasp.6.4.3/bin/vasp_std" # VASP実行コマンド (nohupはスクリプト内で制御)
VASP_TEMPLATE_DIR="${PROJECT_ROOT}/vasp_templates"

# --- 構造ジェネレータの選択 ---
export HDNNP_GEN_ELEMENTAL="true"
export HDNNP_GEN_SIMPLE_PROTOTYPE="true"
export HDNNP_GEN_INTERMETALLIC="true"
export HDNNP_GEN_SPECIFIC_TERNARY="true"
export HDNNP_GEN_TCP="true"
export HDNNP_GEN_LAVES="true"
export HDNNP_GEN_DOPED_ALLOY="true"

export HDNNP_GEN_ORTHORHOMBIC="false"
export HDNNP_GEN_TERNARY_FCC="false"
export HDNNP_GEN_TERNARY_B2="false"
export HDNNP_GEN_TERNARY_HEXAGONAL="false"
export HDNNP_GEN_PEROVSKITE="false"

export HDNNP_GEN_STRAINED="true"
export HDNNP_GEN_RATTLED="true"

export HDNNP_GEN_DEFECT="true"
export HDNNP_GEN_SURFACE="false"
export HDNNP_GEN_RANDOM_ALLOY="false"

# ----------------------------------------------------------------------
# --- コマンド確認 ---
# ----------------------------------------------------------------------
if ! command -v jq &> /dev/null; then echo "Error: 'jq' required." >&2; exit 1; fi
if ! command -v bc &> /dev/null; then echo "Error: 'bc' required." >&2; exit 1; fi
if ! command -v grep &> /dev/null; then echo "Error: 'grep' required." >&2; exit 1; fi

if [ ! -f "${PROJECT_ROOT}/hdnnp/config.py" ]; then
    echo "Error: hdnnp/config.py not found." >&2
    exit 1
fi

PREPARE_VASP_SCRIPT="${PROJECT_ROOT}/scripts/prepare_vasp_input.py"
if [ ! -f "${PREPARE_VASP_SCRIPT}" ]; then
    echo "Error: ${PREPARE_VASP_SCRIPT} not found." >&2
    exit 1
fi

# --- ディレクトリ構造 ---
DATA_BASE_DIR="${PROJECT_ROOT}/data"
CYCLE_BASE_DIR="${PROJECT_ROOT}/expansion_cycles"

# --- ログ設定 ---
MAIN_LOG_FILE="${CYCLE_BASE_DIR}/cycle_main_$(date "+%Y%m%d_%H%M").log"
SUMMARY_LOG_FILE="${CYCLE_BASE_DIR}/ALL_CYCLES_SUMMARY.txt"
mkdir -p "${CYCLE_BASE_DIR}"

log() {
    echo -e "$(date "+%Y-%m-%d %H:%M:%S") | $1" | tee -a "${MAIN_LOG_FILE}"
}

# --- VASP実行関数 ---
run_vasp_job() {
    local calc_dir="$1"
    local poscar_file="$2"
    local job_name
    job_name=$(basename "${calc_dir}")
    
    log "  [VASP] Preparing inputs for ${job_name} in ${calc_dir}"
    mkdir -p "${calc_dir}"
    cp "${poscar_file}" "${calc_dir}/POSCAR"
    
    python "${PREPARE_VASP_SCRIPT}" \
        --poscar "${calc_dir}/POSCAR" \
        --template-dir "${VASP_TEMPLATE_DIR}" \
        --output-dir "${calc_dir}"
    if [ $? -ne 0 ]; then return 1; fi
    
    log "  [VASP] Starting VASP job for ${job_name}..."
    local log_file="${calc_dir}/vasp.log"
    local out_file="${calc_dir}/vasp.out"
    
    cd "${calc_dir}"
    nohup ${VASP_CMD} > "${out_file}" 2> "${log_file}" &
    local vasp_pid=$!
    cd "${PROJECT_ROOT}"
    
    local timeout=43200 # 12 hours
    local start_time=$(date +%s)
    local last_mod_time=0
    
    sleep 5
    if [ -f "${log_file}" ]; then last_mod_time=$(stat -c %Y "${log_file}"); else last_mod_time=${start_time}; fi
    
    while true; do
        if ! ps -p ${vasp_pid} > /dev/null; then break; fi
        
        if [ -f "${log_file}" ]; then
            local current_mod_time=$(stat -c %Y "${log_file}")
            if [ "${current_mod_time}" -gt "${last_mod_time}" ]; then last_mod_time=${current_mod_time}; fi
        fi
        
        local elapsed_mod=$(( $(date +%s) - last_mod_time ))
        if [ ${last_mod_time} -ne 0 ] && [ ${elapsed_mod} -gt 1200 ]; then
             log "  [VASP] Log silent for ${elapsed_mod}s. Assuming job finished/frozen."
             if ps -p ${vasp_pid} > /dev/null; then kill ${vasp_pid}; fi
             break
        fi

        local elapsed_total=$(( $(date +%s) - start_time ))
        if [ ${elapsed_total} -gt ${timeout} ]; then
            log "  [VASP] Timeout. Killing PID ${vasp_pid}."
            kill -9 ${vasp_pid}; return 1
        fi
        sleep 30
    done
    
    if [ ! -f "${calc_dir}/OUTCAR" ] || ! grep -q "writing wavefunctions" "${calc_dir}/vasp.out"; then
        log "  [VASP] !!! FAILED: Completion message not found in vasp.out (${job_name})."
        return 1
    fi
    log "  [VASP] Job ${job_name} completed."
    return 0
}

# ======================================================================
# --- メイン実行部 ---
# ======================================================================
log "========================================================================"
log "--- HDNNP 全自動拡張サイクル開始 ---"
log "最大サイクル数: ${MAX_CYCLES}"
log "最終サイクル停止地点: ${FINAL_CYCLE_STOP_POINT}"
log "========================================================================"

echo "HDNNP Automated Expansion Cycle Summary" > "${SUMMARY_LOG_FILE}"
echo "Config: Stop Final Cycle at '${FINAL_CYCLE_STOP_POINT}'" >> "${SUMMARY_LOG_FILE}"
echo "Run started at: $(date)" >> "${SUMMARY_LOG_FILE}"
echo "=======================================" >> "${SUMMARY_LOG_FILE}"

# --- 初期データチェック ---
if [ ! -d "${DATA_BASE_DIR}/cycle_0/processed" ]; then
    log "!!! ERROR: cycle_0 data not found."
    exit 1
fi

declare -a PREVIOUS_MAX_RMSE_LIST=()
CONVERGENCE_COUNTER=0

# --- サイクルループ ---
for i in $(seq 0 $((MAX_CYCLES - 1))); do
    log "" | tee -a "${SUMMARY_LOG_FILE}"
    log "==================== [ サイクル $i 開始 ] ====================" | tee -a "${SUMMARY_LOG_FILE}"
    
    # 最終サイクルかどうかを判定フラグにセット
    IS_FINAL_CYCLE=false
    if [ "$i" -eq "$((MAX_CYCLES - 1))" ]; then
        IS_FINAL_CYCLE=true
        log "※ これは最終サイクルです。設定により '${FINAL_CYCLE_STOP_POINT}' で終了します。"
    fi

    CURRENT_DATA_DIR="${DATA_BASE_DIR}/cycle_${i}/processed"
    CURRENT_CHECKPOINT_DIR="${CYCLE_BASE_DIR}/cycle_${i}"
    CURRENT_LOG_FILE="${CURRENT_CHECKPOINT_DIR}/cycle_${i}_run.log"
    mkdir -p "${CURRENT_CHECKPOINT_DIR}"
    
    {
        # シンボリックリンク更新
        rm -f "${PROJECT_ROOT}/data/processed"
        ln -sfn "${CURRENT_DATA_DIR}" "${PROJECT_ROOT}/data/processed"

        # ------------------------------------------------------------
        # Step 1 & 2: 学習・推論・外挿診断
        # ------------------------------------------------------------
        log "[Step 1/9] Training (run_train.py)..."
        python "${PROJECT_ROOT}/scripts/run_train.py" \
            --CHECKPOINT_DIR "${CURRENT_CHECKPOINT_DIR}" \
            --n-ensembles ${N_ENSEMBLES}
        if [ $? -ne 0 ]; then log "!!! FAILED: Training"; exit 1; fi

        log "[Step 2/9] Inference (model_0)..."
        INFER_LOG_FILE="${CURRENT_CHECKPOINT_DIR}/infer_cycle_${i}_model_0.log"
        python "${PROJECT_ROOT}/scripts/run_infer.py" \
            --CHECKPOINT_DIR "${CURRENT_CHECKPOINT_DIR}" \
            --model-file "model_0.pt" \
            --metrics-file "metrics_0.json" > "${INFER_LOG_FILE}" 2>&1
        if [ $? -ne 0 ]; then log "!!! FAILED: Inference"; exit 1; fi
        
        log "[Step 2/9] Diagnosing Outliers..."
        python "${PROJECT_ROOT}/scripts/diagnose_outliers.py" \
            --checkpoint-dir "${CURRENT_CHECKPOINT_DIR}" \
            --log-file "${INFER_LOG_FILE}" | tee -a "${SUMMARY_LOG_FILE}"
        if [ $? -ne 0 ]; then log "!!! FAILED: Outlier diagnosis"; exit 1; fi

        # ★★★ 停止判定: training ★★★
        if [ "$IS_FINAL_CYCLE" = true ] && [ "${FINAL_CYCLE_STOP_POINT}" == "training" ]; then
            log "--- 最終サイクル設定 (training) により終了します ---"
            echo "--- Stopped at stage: training (Final Cycle) ---" >> "${SUMMARY_LOG_FILE}"
            exit 0
        fi

        # ------------------------------------------------------------
        # Step 3: カバーギャップ分析
        # ------------------------------------------------------------
        log "[Step 3/9] Analyzing Coverage Gaps..."
        python "${PROJECT_ROOT}/scripts/analyze_coverage_gaps.py" --checkpoint-dir "${CURRENT_CHECKPOINT_DIR}"
        if [ $? -ne 0 ]; then log "!!! FAILED: Coverage gap analysis"; exit 1; fi

        # ★★★ 停止判定: analysis ★★★
        if [ "$IS_FINAL_CYCLE" = true ] && [ "${FINAL_CYCLE_STOP_POINT}" == "analysis" ]; then
            log "--- 最終サイクル設定 (analysis) により終了します ---"
            echo "--- Stopped at stage: analysis (Final Cycle) ---" >> "${SUMMARY_LOG_FILE}"
            exit 0
        fi

        # ------------------------------------------------------------
        # Step 4: キーモチーフ抽出
        # ------------------------------------------------------------
        log "[Step 4/9] Extracting Key Motifs..."
        MOTIF_FILE="${CURRENT_CHECKPOINT_DIR}/key_motifs.json"
        python "${PROJECT_ROOT}/scripts/extract_key_motifs.py" \
            --checkpoint-dir "${CURRENT_CHECKPOINT_DIR}" | tee -a "${SUMMARY_LOG_FILE}"
        if [ $? -ne 0 ]; then log "!!! FAILED: Motif extraction"; exit 1; fi

        # ★★★ 停止判定: extraction ★★★
        if [ "$IS_FINAL_CYCLE" = true ] && [ "${FINAL_CYCLE_STOP_POINT}" == "extraction" ]; then
            log "--- 最終サイクル設定 (extraction) により終了します ---"
            echo "--- Stopped at stage: extraction (Final Cycle) ---" >> "${SUMMARY_LOG_FILE}"
            exit 0
        fi

        # --- モチーフ枯渇チェック ---
        HIGH_SCORE_MOTIF_COUNT=$(jq --argjson threshold ${MOTIF_SCORE_THRESHOLD} \
            '(.target_distances | map(select(.score > $threshold)) | length) + (.target_angles | map(select(.score > $threshold)) | length)' \
            "${MOTIF_FILE}")
        
        if [ "${HIGH_SCORE_MOTIF_COUNT}" -eq 0 ]; then
            log "--- キーモチーフ枯渇により終了 ---"
            echo "--- Finished (Motif Exhaustion) ---" >> "${SUMMARY_LOG_FILE}"
            # モチーフがない場合は、どの設定でもこれ以上進めないので終了
            exit 0
        fi

        # ------------------------------------------------------------
        # Step 5: 代理構造設計
        # ------------------------------------------------------------
        log "[Step 5/9] Designing Surrogate Structures..."
        python "${PROJECT_ROOT}/scripts/design_surrogate_structures.py" \
            --checkpoint-dir "${CURRENT_CHECKPOINT_DIR}" \
            --parallel 2>&1 | grep -v 'Scoring templates (parallel):.*%' | tee -a "${SUMMARY_LOG_FILE}"
        
        if [ ${PIPESTATUS[0]} -ne 0 ]; then 
            log "!!! FAILED: Surrogate design"; exit 1; 
        fi

        # ★★★ 停止判定: design ★★★
        if [ "$IS_FINAL_CYCLE" = true ] && [ "${FINAL_CYCLE_STOP_POINT}" == "design" ]; then
            log "--- 最終サイクル設定 (design) により終了します ---"
            log "    生成されたPOSCARは ${CURRENT_CHECKPOINT_DIR}/dft_candidates にあります。"
            echo "--- Stopped at stage: design (Final Cycle) ---" >> "${SUMMARY_LOG_FILE}"
            exit 0
        fi

        candidate_dir="${CURRENT_CHECKPOINT_DIR}/dft_candidates"
        poscar_files=$(find "${candidate_dir}" -name "best_template_*.poscar")
        if [ -z "${poscar_files}" ]; then
            log "!!! FAILED: No candidates generated."
            exit 1
        fi

        # ------------------------------------------------------------
        # Step 6: VASP計算
        # ------------------------------------------------------------
        log "[Step 6/9] Running VASP Calculations..."
        vasp_calc_base_dir="${CURRENT_CHECKPOINT_DIR}/dft_calculations"
        all_vasp_success=true
        
        for poscar_file in ${poscar_files}; do
            structure_name=$(basename "${poscar_file}" .poscar)
            calc_dir="${vasp_calc_base_dir}/${structure_name}"
            
            run_vasp_job "${calc_dir}" "${poscar_file}"
            if [ $? -ne 0 ]; then
                log "!!! FAILED: VASP job ${structure_name}"
                all_vasp_success=false
            fi
        done
        
        if [ "${all_vasp_success}" = false ]; then
            log "!!! ERROR: Some VASP jobs failed."
            exit 1
        fi

        # ★★★ 停止判定: vasp ★★★
        if [ "$IS_FINAL_CYCLE" = true ] && [ "${FINAL_CYCLE_STOP_POINT}" == "vasp" ]; then
            log "--- 最終サイクル設定 (vasp) により終了します ---"
            log "    計算結果は ${vasp_calc_base_dir} にあります。"
            echo "--- Stopped at stage: vasp (Final Cycle) ---" >> "${SUMMARY_LOG_FILE}"
            exit 0
        fi

        # ------------------------------------------------------------
        # Step 7 & 8: データ抽出と更新
        # ------------------------------------------------------------
        # 最終サイクルかつ "full" でない場合は既に終了しているはずだが、
        # "full" または 最終サイクル以外の場合はここに来る。
        
        next_cycle_num=$((i + 1))
        NEXT_DATA_DIR_PROCESSED="${DATA_BASE_DIR}/cycle_${next_cycle_num}/processed"
        mkdir -p "${DATA_BASE_DIR}/cycle_${next_cycle_num}/raw"
        mkdir -p "${NEXT_DATA_DIR_PROCESSED}"
        
        cp -r "${CURRENT_DATA_DIR}/"* "${NEXT_DATA_DIR_PROCESSED}/"
        
        log "[Step 7/9] Extracting VASP data..."
        for calc_dir in "${vasp_calc_base_dir}"/*; do
            if [ -d "${calc_dir}" ] && [ -f "${calc_dir}/OUTCAR" ]; then
                structure_name=$(basename "${calc_dir}")
                python "${PROJECT_ROOT}/scripts/run_extract.py" \
                    --case-dir "${calc_dir}" \
                    --out-dir "${NEXT_DATA_DIR_PROCESSED}" \
                    --name-prefix "surrogate_cycle${i}_${structure_name}"
            fi
        done
        
        log "[Step 8/9] Updating splits.json..."
        python "${PROJECT_ROOT}/scripts/make_splits.py" \
            --processed-dir "${NEXT_DATA_DIR_PROCESSED}" \
            --update \
            --base-splits-json "${NEXT_DATA_DIR_PROCESSED}/splits.json" \
            --splits-filename "splits.json"

        # ------------------------------------------------------------
        # Step 9: 終了判定 (RMSE & Convergence)
        # ------------------------------------------------------------
        log "[Step 9/9] Checking termination criteria..."
        ALL_MODELS_PASSED_THRESHOLD=true
        CURRENT_MAX_RMSE="0.0"

        for ens_idx in $(seq 0 $((N_ENSEMBLES - 1))); do
            MODEL_NAME="model_${ens_idx}.pt"
            METRICS_FILE="metrics_${ens_idx}.json"
            
            if [ $ens_idx -ne 0 ]; then
                python "${PROJECT_ROOT}/scripts/run_infer.py" \
                    --CHECKPOINT_DIR "${CURRENT_CHECKPOINT_DIR}" \
                    --model-file "${MODEL_NAME}" \
                    --metrics-file "${METRICS_FILE}" > /dev/null 2>&1
            fi
            
            METRICS_PATH="${CURRENT_CHECKPOINT_DIR}/${METRICS_FILE}"
            if [ -f "${METRICS_PATH}" ]; then
                current_rmse=$(python -c "import json; f=open(r'${METRICS_PATH}'); data=json.load(f); print(data.get('Test', {}).get('Energy RMSE (eV/atom)', 'null')); f.close()")
                
                log "    Model ${ens_idx} RMSE: ${current_rmse}" | tee -a "${SUMMARY_LOG_FILE}"
                
                if [ "${current_rmse}" != "null" ]; then
                    if (( $(echo "${current_rmse} > ${RMSE_THRESHOLD}" | bc -l) )); then
                        ALL_MODELS_PASSED_THRESHOLD=false
                    fi
                    if (( $(echo "${current_rmse} > ${CURRENT_MAX_RMSE}" | bc -l) )); then
                        CURRENT_MAX_RMSE=${current_rmse}
                    fi
                fi
            fi
        done

        if [ "${ALL_MODELS_PASSED_THRESHOLD}" = true ]; then
            log "--- 終了条件達成 (RMSEクリア) ---"
            echo "--- Finished (RMSE Threshold) ---" >> "${SUMMARY_LOG_FILE}"
            break
        fi
        
        # 収束判定 (Diminishing Returns)
        LAST_MAX_RMSE=""
        if [ ${#PREVIOUS_MAX_RMSE_LIST[@]} -gt 0 ]; then
            LAST_MAX_RMSE=${PREVIOUS_MAX_RMSE_LIST[${#PREVIOUS_MAX_RMSE_LIST[@]}-1]}
        fi
        
        IMPROVEMENT_OCCURRED=false
        if [ -n "${LAST_MAX_RMSE}" ] && (( $(echo "${LAST_MAX_RMSE} > 0" | bc -l) )); then
            IMPROVEMENT_RATE=$(echo "scale=10; (${LAST_MAX_RMSE} - ${CURRENT_MAX_RMSE}) / ${LAST_MAX_RMSE}" | bc -l)
            log "    Improvement Rate: ${IMPROVEMENT_RATE}"
            if (( $(echo "${IMPROVEMENT_RATE} > ${CONVERGENCE_THRESHOLD}" | bc -l) )); then
                IMPROVEMENT_OCCURRED=true
            fi
        else
            IMPROVEMENT_OCCURRED=true
        fi
        
        if [ "${IMPROVEMENT_OCCURRED}" = true ]; then
            CONVERGENCE_COUNTER=0
        else
            CONVERGENCE_COUNTER=$((CONVERGENCE_COUNTER + 1))
        fi
        PREVIOUS_MAX_RMSE_LIST+=(${CURRENT_MAX_RMSE})
        
        if [ ${CONVERGENCE_COUNTER} -ge ${CONVERGENCE_PATIENCE} ]; then
            log "--- 終了条件達成 (改善収束) ---"
            echo "--- Finished (Convergence) ---" >> "${SUMMARY_LOG_FILE}"
            break
        fi

    } 2>&1 | tee "${CURRENT_LOG_FILE}"
    
    if [ "$IS_FINAL_CYCLE" = true ]; then
        log "--- 最大サイクル数到達 (Final Cycle Completed) ---"
        echo "--- Finished (Max Cycles) ---" >> "${SUMMARY_LOG_FILE}"
    fi
done

# 後始末
rm -f "${PROJECT_ROOT}/data/processed"
echo "Run finished at: $(date)" >> "${SUMMARY_LOG_FILE}"
exit 0