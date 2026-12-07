"""Train and evaluate the Qwen3 student in thinking mode on Luna's public solutions."""



def visible_answer(text):
    close = text.lower().rfind("</think>")
    if close >= 0:
        text = text[close + len("</think>"):]
    if "<think>" in text.lower():
        return ""
    return text.strip()


