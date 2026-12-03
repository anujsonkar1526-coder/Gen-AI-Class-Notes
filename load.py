from pypdf import PdfReader

def load_pdf(path):
    reader=PdfReader(path)
    text=""
    for page in reader.pages:
        text+=page.extract_text()
    return text

if __name__=="__main__":
    text=load_pdf("/Users/anujsonkar/Desktop/Gen AI /Basic/Lec-01/sample.pdf/epa_sample_letter_sent_to_commissioners_dated_february_29_2015.pdf")
    print(text[0:300])    