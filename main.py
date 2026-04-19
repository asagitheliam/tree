import spacy
import benepar
from nltk import Tree
from spacy import displacy

# Load spaCy model
nlp = spacy.load("en_core_web_md")

# Add benepar to pipeline
if not nlp.has_pipe("benepar"):
    benepar.download('benepar_en3')
    nlp.add_pipe("benepar", config={"model": "benepar_en3"})

def save_trees_to_html(doc, filename="trees.html"):
    html_content = """
    <html>
    <head>
    <style>
    body { font-family: Arial; }
    .container { display: flex; margin-bottom: 40px; }
    .box { width: 50%; padding: 10px; }
    h2 { color: #2c3e50; }
    pre { background: #f4f4f4; padding: 10px; }
    </style>
    </head>
    <body>
    """

    for i, sent in enumerate(doc.sents):
        html_content += f"<h2>Sentence {i+1}: {sent.text}</h2>"
        html_content += "<div class='container'>"

        # Constituency Tree
        html_content += "<div class='box'><h3>Constituency Tree</h3>"
        try:
            parse_str = sent._.parse_string
            tree = Tree.fromstring(parse_str)
            html_content += f"<pre>{tree.pformat()}</pre>"
        except Exception as e:
            html_content += f"<p>Error: {e}</p>"
        html_content += "</div>"

        # Dependency Tree
        html_content += "<div class='box'><h3>Dependency Tree</h3>"
        dep_html = displacy.render(sent, style="dep", page=False)
        html_content += dep_html
        html_content += "</div>"

        html_content += "</div>"

    html_content += "</body></html>"

    with open(filename, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"Saved to {filename}")


# ===== MAIN =====
if __name__ == "__main__":
    
    # 4 loại câu khác nhau
    text = """
    I love learning NLP.
    What are you doing now?
    Please close the door.
    If it rains, we will stay home.
    """

    doc = nlp(text)
    save_trees_to_html(doc)