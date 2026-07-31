import streamlit as st
import pandas as pd
import numpy as np
import gensim
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title('🫖 紅茶ハイブリッドレコメンド')

# --- 1. TSVデータの読み込みと前処理 ---
@st.cache_data
def load_tea_data():
    df = pd.read_csv("data/teas.tsv", sep="\t")
    df.columns = df.columns.str.strip()
    
    def clean_tags(tag_str):
        if pd.isna(tag_str) or str(tag_str).strip() == "":
            return "tea"
        return str(tag_str).replace("[", "").replace("]", "").replace("'", "").replace('"', "").replace(",", " ")

    df['clean_tags'] = df['tag'].apply(clean_tags)
    return df

df = load_tea_data()

# 辞書の作成
tea_titles = df['title'].tolist()
tea_ids = df['movie_id'].astype(str).tolist()
tea_id_to_title = dict(zip(tea_ids, tea_titles))
tea_title_to_id = dict(zip(tea_titles, tea_ids))
title_to_index = pd.Series(df.index, index=df['title']).drop_duplicates()

# --- 2. TF-IDF（タグ類似度）の準備 ---
tfidf = TfidfVectorizer(token_pattern=r'(?u)\b\w+\b')
tfidf_matrix = tfidf.fit_transform(df['clean_tags'])
tag_cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# --- 3. item2vec（購買履歴モデル）の読み込み ---
@st.cache_resource
def load_item2vec_model():
    try:
        return gensim.models.word2vec.Word2Vec.load("data/item2vec.model")
    except Exception as e:
        return None

i2v_model = load_item2vec_model()


# --- サイドバー：レコメンドエンジンの切り替え ---
st.sidebar.header("⚙️ レコメンド設定")

# 内部で判定しやすいキー値でラジオボタンを作成
algo = st.sidebar.radio(
    "おすすめの計算方法を選択:",
    options=["tfidf", "item2vec"],
    format_func=lambda x: "🌿 タグ・フレーバー類似度 (TF-IDF)" if x == "tfidf" else "🛒 過去の購買履歴パターン (item2vec)"
)


# --- メインコンテンツ：1つの茶葉からおすすめ ---
st.markdown("## 1つの茶葉から似ているお茶を探す")
selected_tea = st.selectbox("お気に入りの茶葉を選んでください", tea_titles)
selected_tea_id = str(tea_title_to_id[selected_tea])

st.markdown(f"### 「{selected_tea}」に似ているおすすめ茶葉")

if algo == "tfidf":
    # --- 【TF-IDF モード】 ---
    idx = title_to_index[selected_tea]
    sim_scores = list(enumerate(tag_cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:6]
    
    results = df.iloc[[i[0] for i in sim_scores]][['title', 'genre', 'tag']].copy()
    results['計算方式'] = "TF-IDF (タグ類似度)"
    results['類似度スコア'] = [round(i[1], 4) for i in sim_scores]
    st.dataframe(results.reset_index(drop=True))

elif algo == "item2vec":
    # --- 【item2vec モード】 ---
    if i2v_model is not None and selected_tea_id in i2v_model.wv:
        results = []
        for tea_id, score in i2v_model.wv.most_similar(selected_tea_id):
            title = tea_id_to_title.get(str(tea_id), f"ID:{tea_id} (未登録)")
            tag = df.loc[df['movie_id'].astype(str) == str(tea_id), 'tag'].values
            tag_str = tag[0] if len(tag) > 0 else ""
            results.append({
                "title": title, 
                "tag": tag_str, 
                "計算方式": "item2vec (購買履歴)", 
                "類似度スコア": round(score, 4)
            })
        st.dataframe(pd.DataFrame(results))
    else:
        st.warning(f"⚠️ item2vecモデル内に「{selected_tea} (ID:{selected_tea_id})」の学習データが見つかりません。")


st.markdown("---")


# --- メインコンテンツ：複数の茶葉からおすすめ ---
st.markdown("## 複数の茶葉からおすすめを探す")
selected_teas = st.multiselect("好きな茶葉を複数選んでください", tea_titles)

if len(selected_teas) > 0:
    st.markdown("### あなたの好みに合うおすすめ茶葉")
    
    if algo == "tfidf":
        # --- 【TF-IDF 複数】 ---
        selected_indices = [title_to_index[tea] for tea in selected_teas]
        user_sim_scores = np.mean(tag_cosine_sim[selected_indices], axis=0)
        
        sim_scores = list(enumerate(user_sim_scores))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = [i for i in sim_scores if i[0] not in selected_indices][:5]
        
        results = df.iloc[[i[0] for i in sim_scores]][['title', 'genre', 'tag']].copy()
        results['計算方式'] = "TF-IDF (タグ類似度)"
        results['類似度スコア'] = [round(i[1], 4) for i in sim_scores]
        st.dataframe(results.reset_index(drop=True))

    elif algo == "item2vec":
        # --- 【item2vec 複数】 ---
        if i2v_model is not None:
            selected_ids = [str(tea_title_to_id[tea]) for tea in selected_teas]
            vectors = [i2v_model.wv.get_vector(m_id) for m_id in selected_ids if m_id in i2v_model.wv]
            
            if len(vectors) > 0:
                user_vector = np.mean(vectors, axis=0)
                recommend_results = []
                for tea_id, score in i2v_model.wv.most_similar(user_vector):
                    if str(tea_id) not in selected_ids:
                        title = tea_id_to_title.get(str(tea_id), f"ID:{tea_id} (未登録)")
                        tag = df.loc[df['movie_id'].astype(str) == str(tea_id), 'tag'].values
                        tag_str = tag[0] if len(tag) > 0 else ""
                        recommend_results.append({
                            "title": title, 
                            "tag": tag_str, 
                            "計算方式": "item2vec (購買履歴)", 
                            "類似度スコア": round(score, 4)
                        })
                st.dataframe(pd.DataFrame(recommend_results))
            else:
                st.warning("⚠️ 選択された茶葉の学習データが item2vec にありません。")
        else:
            st.error("⚠️ item2vecモデルが読み込めていません。")