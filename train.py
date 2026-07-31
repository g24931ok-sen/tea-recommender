import gensim
from gensim.models import Word2Vec

# 1. 履歴テキストファイルを読み込む
sentences = []
with open("data/user_history.txt", "r", encoding="utf-8") as f:
    for line in f:
        # 1行ずつ読み込んで、スペースで区切ってリストにする ['1', '3', '5']
        tokens = line.strip().split()
        if tokens:
            sentences.append(tokens)

# 2. Word2Vec(item2vec)の学習
# vector_size: ベクトルの次元数, window: 近傍の範囲, min_count: 最小出現回数
model = Word2Vec(
    sentences=sentences, 
    vector_size=32, 
    window=5, 
    min_count=1, 
    sg=1,          # Skip-gramモデル（アイテムレコメンドに向いています）
    epochs=50      # 学習回数
)

# 3. モデルを保存する（これで Streamlit から読み込めるようになります！）
model.save("data/item2vec.model")
print("モデルの学習と保存が完了しました！")