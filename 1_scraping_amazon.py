#################################################################################################################################################################
###############################   1.  IMPORTING MODULES AND INITIALIZING VARIABLES   ############################################################################
#################################################################################################################################################################

from dotenv import load_dotenv
import os
import requests
import json
import pandas as pd
import glob

pd.options.mode.chained_assignment = None

load_dotenv()

###############################   HEADERS (DON'T CHANGE)   #######################################################################################################
headers = {
    'Authorization': 'Bearer '+os.getenv('BRIGHTDATA_API_KEY'),
    'Content-Type': 'application/json',
}

headers_status = {
    'Authorization': 'Bearer '+os.getenv('BRIGHTDATA_API_KEY'),
}

products = pd.read_excel("products.xlsx")

#################################################################################################################################################################
###############################   2.  IF SnapshotID IS NOT SET, TRIGGER SCRAPING OF AMAZON PRODUCT REVIEWS   ###################################################
#################################################################################################################################################################

file_exists = os.path.isfile(os.getenv("SNAPSHOT_STORAGE_FILE"))


if not file_exists:

    params = {
        "dataset_id": "gd_le8e811kzy4ggddlq",  # Amazon Reviews scraper
        "include_errors": "true",
    }

    json_data = []

    for ind in products.index:
        if pd.notna(products.loc[ind, "url"]):
            json_data.append({"url": products.loc[ind, "url"]})

    response = requests.post('https://api.brightdata.com/datasets/v3/trigger', params=params, headers=headers, json=json_data)

    response.raise_for_status()
    result = response.json()

    print("Trigger response:", result)
    
    with open(os.getenv("SNAPSHOT_STORAGE_FILE"), "w") as f:
        f.write(str(result["snapshot_id"]))


else:

#################################################################################################################################################################
###############################   3.  IF SnapshotID IS SET, GET BACK THE SCRAPED REVIEW DATA   ################################################################
#################################################################################################################################################################


###############################   CHECK WHETHER ALL PRODUCTS ARE SCRAPED   ######################################################################################

    with open(os.getenv("SNAPSHOT_STORAGE_FILE"), "r") as f:
        snapshot_id = f.read().strip()

    response = requests.get('https://api.brightdata.com/datasets/v3/progress/'+snapshot_id, headers=headers_status)
    
    response.raise_for_status()
    status = response.json()['status']

    print("status")
    print(status)


    snapshot_ready = False

    if(status == "ready"):
        print("Snapshot is ready")
        snapshot_ready = True
    else:
        print("Snapshot is NOT READY YET")


    print("")

###############################   IF ALL PRODUCTS ARE READY, FETCH REVIEW DATA AND WRITE TO FILES   ############################################################

    if snapshot_ready:
        print("== > All products are scraped - start writing review data to datasets directory")

        # Clean old data ONLY when we're about to write new data
        folder = os.getenv("DATASET_STORAGE_FOLDER")
        if os.path.exists(folder):
            for f in glob.glob(folder + "*"):
                os.remove(f)
        else:
            os.makedirs(folder)

        response = requests.get('https://api.brightdata.com/datasets/v3/snapshot/'+snapshot_id, headers=headers)

        response.raise_for_status()

        with open(os.path.join(folder, "data.json"), "wb") as f:
            f.write(response.content)

        print("== > Data saved to " + folder + "data.json")

    else:
         print("== > Not all products are scraped yet - try again in a few minutes")