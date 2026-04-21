import PyPDF2

def extract_text_from_pdf(file):
    text = ""

    try:
        reader = PyPDF2.PdfReader(file)

        for page in reader.pages:
            text += page.extract_text() or ""

    except Exception as e:
        print("❌ PDF Error:", e)
        return "Error reading PDF"

    return text
