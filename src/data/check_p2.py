import pdfplumber
import pandas as pd

def check_p2_table():
    path = 'data/raw/dot_pdfs/consumer_submission_2024_annual.pdf'
    with pdfplumber.open(path) as pdf:
        p2 = pdf.pages[1] # Page 2
        tables = p2.extract_tables()
        if len(tables) > 1:
            df = pd.DataFrame(tables[1])
            print("Page 2, Table 2 Content:")
            print(df.to_string())
        else:
            print("Page 2 has only", len(tables), "tables")

if __name__ == "__main__":
    check_p2_table()
