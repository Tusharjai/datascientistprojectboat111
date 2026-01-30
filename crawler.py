import requests
from bs4 import BeautifulSoup
from readability import Document

def extract_website_text(url: str):
    response = requests.get(url, timeout=10)
    response.raise_for_status()

    doc = Document(response.text)
    html = doc.summary()

    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    text = soup.get_text(separator=" ")
    text = " ".join(text.split())

    title = doc.title()

    return text, title
