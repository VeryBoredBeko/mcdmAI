import spacy

nlp = spacy.load("en_core_web_md")

token = nlp("weight")
keywords = nlp("density mass weight volume gravity lightweight heavy")

# Check individual similarities
for word in keywords:
    print(f"Similarity with '{word.text}': {token.similarity(word):.4f}")