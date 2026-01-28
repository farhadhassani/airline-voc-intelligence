import pdfplumber
import pandas as pd
import pathlib

def find_detailed_tables():
    pdf_path = pathlib.Path('data/raw/dot_pdfs/consumer_submission_2024_annual.pdf')
    print(f"Scanning: {pdf_path}")
    
    # We are looking for breakdown by category (e.g. Flight Problems, Baggage) 
    # and maybe by airline
    keywords = ["Flight Problems", "Baggage", "Refunds", "Customer Service", "Oversales"]
    
    with pdfplumber.open(pdf_path) as pdf:
        found_count = 0
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            
            # Check for key terms in page text to identify relevant sections
            matches = [k for k in keywords if k.lower() in text.lower()]
            if len(matches) > 2:
                print(f"\n--- Page {i+1} Potential Match ({', '.join(matches)}) ---")
                tables = page.extract_tables()
                if tables:
                    for j, table in enumerate(tables):
                        # Convert to df for easier inspection
                        df = pd.DataFrame(table)
                        # Check header row (usually first row)
                        first_row = " ".join([str(c) for c in table[0] if c]).lower()
                        
                        if any(k.lower() in first_row for k in keywords):
                            print(f"✅ Table {j+1} appears to be complaint categories!")
                            print(df.head(3).to_string(index=False, header=False))
                            found_count += 1
                        else:
                             # sometimes header is split, check deeper
                            print(f"Table {j+1}:")
                            print(df.head(3).to_string(index=False, header=False))
        
        if found_count == 0:
            print("\n❌ No detailed complaint category tables found.")
        else:
            print(f"\n✅ Found {found_count} likely relevant tables.")

if __name__ == "__main__":
    find_detailed_tables()
