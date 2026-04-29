import spacy

# Load a model with vectors
nlp = spacy.load("en_core_web_md")

# Compare similarity
doc1 = nlp("heavy")
doc2 = nlp("light")
print(doc1.similarity(doc2))  # Returns a similarity score
