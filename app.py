import streamlit as st
import torch

st.set_page_config(page_title="LOGIC HACKER // AI解析端末", page_icon="⚡", layout="centered")

if "cost" not in st.session_state:
    st.session_state.cost = 100
if "logs" not in st.session_state:
    st.session_state.logs = []

# --- 1. 先に画面を表示して体感速度を上げる ---
st.title("⚡ LOGIC HACKER // AI解析端末")
st.caption("ステータス: コマンド待機中（お節介モード: OFF）")

col_m1, col_m2 = st.columns([3, 1])
with col_m1:
    st.progress(st.session_state.cost / 100, text=f"残りリソース: {st.session_state.cost} / 100 COST")
with col_m2:
    if st.button("🔄 新しい問題", use_container_width=True):
        st.session_state.cost = 100
        st.session_state.logs = []
        st.rerun()

st.divider()

problem = st.text_area("1. 解析対象の問題・課題", height=100, placeholder="例：りんご1個120円、バナナ1本80円。合計10個買って1000円だったとき、りんごは何個？")
my_thought = st.text_area("2. 自分の途中式・仮説（空欄でも可）", height=80, placeholder="例：1000 ÷ (120 + 80) = 5個 だからりんごは5個？")

st.write("### 3. 実行コマンドを選択（主導権はあなたにあります）")
c1, c2 = st.columns(2)
c3, c4 = st.columns(2)

selected_cmd = None
cost_needed = 0
is_cheat = False

with c1:
    if st.button("🔍 バグ検知 (-20 COST)", use_container_width=True):
        selected_cmd = "[バグ検知] 俺の途中式・仮説にある論理エラーや計算の穴だけを特定しろ。答えは絶対に出すな。"
        cost_needed = 20
with c2:
    if st.button("⚔️ 武器検索 (-20 COST)", use_container_width=True):
        selected_cmd = "[武器検索] この問題を解くのに必要な公式・法則・考え方だけを箇条書きでリストアップしろ。答えは出すな。"
        cost_needed = 20
with c3:
    if st.button("🛡️ 論破テスト (-30 COST)", use_container_width=True):
        selected_cmd = "[論破テスト] 俺の仮説がなぜ間違っているか、反例や矛盾点を突きつけて論破しろ。正解の数値は言うな。"
        cost_needed = 30
with c4:
    if st.button("💀 強制答え開示 (-90 COST)", use_container_width=True):
        selected_cmd = "[制限解除] リソースを消費して制限を解除した。この問題の最終的な答えと最短の解き方を簡潔に出力しろ。"
        cost_needed = 90
        is_cheat = True

# --- 2. Hugging Faceから学習済みモデルを読み込み ---
@st.cache_resource
def load_ai():
    from unsloth import FastLanguageModel
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = "yuto1202/logic-hacker-qwen3.5-4b",
        max_seq_length = 1024,
        load_in_4bit = True,
    )
    FastLanguageModel.for_inference(model)
    return model, tokenizer

with st.spinner("⚙️ バックグラウンドでAIエンジンを起動中...（初回のみ約30秒かかります）"):
    model, tokenizer = load_ai()

# --- 3. コマンド実行処理 ---
if selected_cmd:
    if not problem.strip():
        st.warning("解析対象の問題を入力してください。")
    elif st.session_state.cost < cost_needed:
        st.error(f"コスト不足です（必要: {cost_needed} / 残り: {st.session_state.cost}）。自力で解くか「新しい問題」でリセットしてください。")
    else:
        st.session_state.cost -= cost_needed
        
        if is_cheat:
            sys_prompt = "あなたは解析ツールです。制限が解除されたため、ユーザーの質問に対して最短の解説と最終的な答えをドライに出力してください。"
        else:
            sys_prompt = (
                "あなたはユーザーの命令で動くドライな論理・数式解析ツールです。"
                "【絶対ルール】最終的な答えの数値や、答えに直結する計算結果は絶対に出力するな。"
                "「頑張ろう」「すごいね」「〜かな？」といった先生気取りの励ましや誘導質問は禁止。事実と論理のみを簡潔に出力しろ。"
            )

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": f"【問題】\n{problem}\n\n【俺の途中考え】\n{my_thought if my_thought else 'なし'}\n\n【命令】\n{selected_cmd}"}
        ]

        with st.spinner("解析プロセス実行中..."):
            inputs = tokenizer.apply_chat_template(
                messages,
                tokenize = True,
                add_generation_prompt = True,
                enable_thinking = False,
                return_tensors = "pt"
            ).to("cuda")

            outputs = model.generate(
                input_ids = inputs,
                max_new_tokens = 256,
                temperature = 0.5,
                repetition_penalty = 1.15,
            )
            response = tokenizer.decode(outputs[0][inputs.shape[-1]:], skip_special_tokens=True)

        st.session_state.logs.insert(0, {
            "cmd": selected_cmd.split("]")[0] + "]",
            "cost": cost_needed,
            "res": response
        })
        st.rerun()

# --- 4. 解析結果ログの表示 ---
if st.session_state.logs:
    st.divider()
    st.subheader("📡 解析出力ログ")
    for log in st.session_state.logs:
        with st.container(border=True):
            st.markdown(f"**実行コマンド:** `{log['cmd']}` （消費: -{log['cost']} COST）")
            st.markdown(log["res"])