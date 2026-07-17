import os
import json
import time
import logging
import base64
import fitz  # PyMuPDF

from dotenv import load_dotenv
from groq import Groq

# ===============================
# Configuration
# ===============================

PDF_FILE = "voters.pdf"
OUTPUT_FOLDER = "output"
OUTPUT_JSON = os.path.join(OUTPUT_FOLDER, "voters.json")
FAILED_FILE = os.path.join(OUTPUT_FOLDER, "failed_pages.txt")

# Using the optimal vision-OCR model from your Groq environment
MODEL = "meta-llama/llama-4-scout-17b-16e-instruct" 
MAX_RETRY = 5
RETRY_DELAY = 20

# ===============================
# Create Folders & Logging
# ===============================

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    filename="logs/extraction.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s"
)

# ===============================
# Groq Client Initialization
# ===============================

load_dotenv()

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

# ===============================
# Load Existing Records (Append Mode)
# ===============================

all_voters = []

if os.path.exists(OUTPUT_JSON):
    try:
        with open(OUTPUT_JSON, "r", encoding="utf-8") as f:
            all_voters = json.load(f)
        print(f"Loaded {len(all_voters)} existing records.")
    except Exception as e:
        print(f"Warning: Could not load existing JSON ({e}). Starting fresh.")
        all_voters = []

# ===============================
# Open Target Document
# ===============================

pdf = fitz.open(PDF_FILE)
print(f"\nTotal Pages in Current PDF: {len(pdf)}\n")

# ===============================
# Structural Vision Prompt
# ===============================

PROMPT = """
You are an expert OCR and structured data extraction assistant.
The uploaded image is a page from an Indian Electoral Roll.

Ignore:
- Candidate photographs
- Logos, emblems, and watermarks
- Decorative elements or empty structural boxes

Extract every single voter record visible on the page. 
You must return your response as a valid JSON object containing an array of voters.

Expected JSON Structure:
{
  "voters": [
    {
      "serial_number": "",
      "epic_number": "",
      "name": "",
      "father_name": "",
      "house_number": "",
      "age": 0,
      "gender": ""
    }
  ]
}

Rules:
1. Output MUST be perfectly valid JSON matching the exact schema above.
2. Do not wrap the output in markdown code blocks (e.g., do not use ```json).
3. Keep names, EPIC codes, and house numbers exactly as they appear in the text.
4. Ensure "age" is parsed cleanly into a standard integer.
5. If any field is missing or unreadable, populate it as an empty string "".
"""

# ===============================
# Process Pages Loop
# ===============================

for page_number in range(len(pdf)):

    print(f"\nProcessing Page {page_number+1}/{len(pdf)}")

    page = pdf.load_page(page_number)
    
    # Render page to a high-quality image (300 DPI for reliable OCR text parsing)
    pix = page.get_pixmap(dpi=300)
    image_bytes = pix.tobytes("png")
    
    # Convert image bytes to a base64 Data URL for the Groq Vision API
    base64_image = base64.b64encode(image_bytes).decode('utf-8')
    data_url = f"data:image/png;base64,{base64_image}"

    success = False

    for retry in range(MAX_RETRY):
        try:
            # Groq Multimodal Chat Completion
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": PROMPT},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": data_url
                                }
                            }
                        ]
                    }
                ],
                # Enforce strict structured JSON mode at the API level
                response_format={"type": "json_object"}
            )

            result = response.choices[0].message.content.strip()

            # Clean fallback in case the model outputs markdown wrappers despite instructions
            if result.startswith("```"):
                result = result.replace("```json", "").replace("```", "").strip()

            parsed_data = json.loads(result)
            
            # Safely extract the list from the root "voters" key object
            page_records = []
            if isinstance(parsed_data, dict):
                if "voters" in parsed_data and isinstance(parsed_data["voters"], list):
                    page_records = parsed_data["voters"]
                else:
                    # Fallback if it used an alternate key name
                    for key in parsed_data.keys():
                        if isinstance(parsed_data[key], list):
                            page_records = parsed_data[key]
                            break
            elif isinstance(parsed_data, list):
                page_records = parsed_data

            if page_records:
                all_voters.extend(page_records)

                # Instantly persist to disk to prevent data loss if interrupted later
                with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
                    json.dump(all_voters, f, indent=4, ensure_ascii=False)

                print("=" * 50)
                print(f"Page {page_number + 1} Completed Successfully")
                print(f"Extracted From Page : {len(page_records)}")
                print(f"Cumulative Dataset  : {len(all_voters)} voters")
                print("=" * 50)

                logging.info(f"Page {page_number+1} success. Extracted {len(page_records)} records.")
                success = True
                break
            else:
                raise Exception("JSON was valid but no voter records array could be extracted.")

        except Exception as e:
            error = str(e)
            print(f"\n[Retry Context] Attempt {retry+1}/{MAX_RETRY} Failed")
            print(f"Error: {error}")
            logging.error(f"Page {page_number+1} - Retry {retry+1}: {error}")

            # Smart Rate Limit & Server Backoff Handling
            if "429" in error:
                print("Groq rate limit triggered. Pausing pipeline for 60 seconds...")
                time.sleep(60)
            elif "503" in error:
                print("Groq service busy. Pausing pipeline for 30 seconds...")
                time.sleep(30)
            else:
                time.sleep(RETRY_DELAY)

    # If all retries fail, cleanly mark the page to skip and continue execution
    if not success:
        print(f"!! Skipping Page {page_number+1} permanently !!")
        logging.error(f"Failed to process Page {page_number+1} after maximum retries.")

        with open(FAILED_FILE, "a", encoding="utf-8") as f:
            f.write(f"Page {page_number+1}\n")

# ===============================
# Run Summary Report
# ===============================

print("\n" + "=" * 60)
print("Vision OCR Batch Processing Completed")
print("=" * 60)
print(f"Total Database Size : {len(all_voters)} records saved")
print(f"Target Destination  : {OUTPUT_JSON}")
print(f"Error Logging File  : {FAILED_FILE}")
print("=" * 60)