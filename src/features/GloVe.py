import gensim.downloader as api

model = api.load("glove-wiki-gigaword-50")

vector = model["king"]

print(vector)
print(len(vector))

print(model.most_similar("king"))

print(model.most_similar(positive=["king", "woman"], negative=["man"], topn=1))
