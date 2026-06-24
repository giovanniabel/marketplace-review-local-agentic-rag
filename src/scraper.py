# --- 1. Importing Modules and Initializing Variables ---

from dotenv import load_dotenv
import os
import requests
import json
import pandas as pd
import glob

pd.options.mode.chained_assignment = None

load_dotenv()

# --- Headers (Don't Change) ---
headers = {
    'Authorization': 'Bearer '+os.getenv('BRIGHTDATA_API_KEY'),
    'Content-Type': 'application/json',
}

headers_status = {
    'Authorization': 'Bearer '+os.getenv('BRIGHTDATA_API_KEY'),
}

products = pd.read_excel("products.xlsx")

# --- 2. If SnapshotID is Not Set, Trigger Scraping ---

snapshot_file = os.getenv("SNAPSHOT_STORAGE_FILE")
snapshot_id = ""

if snapshot_file and os.path.isfile(snapshot_file):
    with open(snapshot_file, "r") as f:
        snapshot_id = f.read().strip()

if not snapshot_id:

    params = {
        "dataset_id": "gd_le8e811kzy4ggddlq",  # Amazon Reviews scraper
        "include_errors": "true",
    }

    json_data = []

    for ind in products.index:
        if pd.notna(products.loc[ind, "url"]):
            json_data.append({"url": products.loc[ind, "url"]})

    try:
        response = requests.post('https://api.brightdata.com/datasets/v3/trigger', params=params, headers=headers, json=json_data)
        response.raise_for_status()
        result = response.json()
        print("Trigger response:", result)
        
        with open(os.getenv("SNAPSHOT_STORAGE_FILE"), "w") as f:
            f.write(str(result["snapshot_id"]))
    except requests.exceptions.HTTPError as e:
        print(f"\n❌ Error triggering BrightData scraping: {e}")
        if 'response' in locals() and response.text:
            print(f"Details from server: {response.text}")
        print("\n💡 Tip: Please check if your BRIGHTDATA_API_KEY in the .env file is correct and your BrightData account/billing is active.")


else:

# --- 3. If SnapshotID is Set, Get Back the Scraped Review Data ---


    # --- Check Whether All Products Are Scraped ---

    # snapshot_id is already loaded and verified non-empty

    try:
        response = requests.get('https://api.brightdata.com/datasets/v3/progress/'+snapshot_id, headers=headers_status)
        response.raise_for_status()
        status = response.json()['status']
        print("status")
        print(status)
    except requests.exceptions.HTTPError as e:
        print(f"\n❌ Error checking scraping progress: {e}")
        if 'response' in locals() and response.text:
            print(f"Details from server: {response.text}")
        print("\n💡 Tip: If your snapshot has expired or is invalid, try deleting the snapshot file and running the script again.")
        status = "error"


    snapshot_ready = False

    if(status == "ready"):
        print("Snapshot is ready")
        snapshot_ready = True
    else:
        print("Snapshot is NOT READY YET")


    print("")

    # --- If All Products Are Ready, Fetch Review Data ---

    if snapshot_ready:
        print("== > All products are scraped - start writing review data to datasets directory")

        # Clean old data ONLY when we're about to write new data
        folder = os.getenv("DATASET_STORAGE_FOLDER")
        if os.path.exists(folder):
            for f in glob.glob(folder + "*"):
                os.remove(f)
        else:
            os.makedirs(folder)

        try:
            response = requests.get('https://api.brightdata.com/datasets/v3/snapshot/'+snapshot_id, headers=headers)
            response.raise_for_status()
            
            with open(os.path.join(folder, "data.json"), "wb") as f:
                f.write(response.content)
            print("== > Data saved to " + folder + "data.json")
        except requests.exceptions.HTTPError as e:
            print(f"\n❌ Error downloading snapshot data: {e}")
            if 'response' in locals() and response.text:
                print(f"Details from server: {response.text}")

    else:
         print("== > Not all products are scraped yet - try again in a few minutes")