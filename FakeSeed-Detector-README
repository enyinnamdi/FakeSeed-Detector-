Project name: FakeSeed Detector
1. Introduction:
Farmers across Africa buy seeds from open markets, roadside sellers, and agro-shops. Many of those seeds are fake: dyed grains, old seeds, or wrong variety packed in a real company's bag.
FakeSeed Detector is a phone app. The farmer pours a handful of seeds on a white cloth, takes a photo, and the AI checks colour, size, shape, and packaging. It says: "Likely genuine 92% match" or "Warning colour and size don't match genuine seeds for this variety. Do not plant."
It saves a whole season of wasted work.

2. Background
This problem is extremely common in Africa. In Kenya, Uganda, Nigeria, Ghana, Tanzania, and Ethiopia, studies have found that 30-50% of seeds sold in informal markets can be counterfeit, adulterated, or expired.
A farmer may spend their last savings on seeds and fertilizer. If the seeds are fake, they don't just lose money they lose 3-4 months of labour, they have no food to eat, and their children may go hungry. Some farmers even give up farming after two bad seasons.
My motivation: I have heard stories of farmers who planted and waited, and only realised in week 3 that nothing was germinating. By then it was too late to replant. It felt unfair that a phone can recognise a face, but cannot help a farmer recognise a fake seed.
This matters because Africa's food starts with a seed. If we cannot trust seeds, we cannot have food security, no matter how much we talk about smart farming.

3. Data and AI techniques
What real seeds look like:
Genuine seeds are uniform in size, same colour, clean. Notice the orange coating — that's the proper chemical treatment from a real company, not random dye.
What fake seeds look like:
Fake sellers often dye ordinary grains to look like treated seeds. Notice the uneven colour, blue/pink patches, and mixed sizes that's a red flag.
What real packaged seeds look like:
Real bags have: company name, variety name (e.g. WH 505), "GOVERNMENT CERTIFIED SEED", weight, batch number, and a certification tag. Fake bags are usually photocopies — blurry logo, no batch number, or wrong spelling.
Healthy vs mouldy / bad seeds:
Healthy seeds are smooth and clean, bad seeds are shrivelled, mouldy, or stained. This is what my AI learns to spot.
Data:
- Photos of genuine seeds: maize, rice, cowpea, groundnut, sorghum from certified seed companies, with permission

- Photos of fake / bad seeds: dyed grains, broken seeds, mixed varieties, mouldy seeds collected from markets

- Photos of seed packaging: real bags vs. photocopied fake bags, with batch numbers and holograms
Germination results: which seed batches actually grew, to label them correctly

AI techniques:
 Image classification with a Convolutional Neural Network (CNN), same idea as dog vs cat, but for seeds
Anomaly detection: learn what a perfect bag of genuine maize seeds looks like, then flag anything that looks different
OCR (text reading): read the batch number and expiry date on the bag and check it against a database of real batches
SMS checker: farmer sends batch number by SMS, gets "Real" or "Fake" reply, for farmers without smartphones.
Demo: I collected 300 photos, 150 genuine maize seeds, 150 fake / dyed grains trained a simple CNN model, and showed it correctly classifying 20 new photos. I also built a Streamlit app prototype and an SMS simulator.

4. How is it used
Used by: Smallholder farmers, women farmers' cooperatives, agro-dealers who want to prove their seeds are real, and extension workers.
Context: At the market, before buying, or at home before planting. No internet needed after download. Farmer puts seeds on a white paper, takes phonto in daylight, gets result in local language: "Good seed" / "Bad seed don't buy."

Affected people:
- Farmers: avoid losing a whole season, save money, plant with confidence
- Honest agro-dealers: can prove their seeds are genuine and charge a fair price
- Seed companies: can protect their brand from fakes
- Families: more food, less hunger, less debt from failed harvests

5. Challenges
What it does NOT solve:
- It does not test if a seed will actually germinate — only what it looks like. A good-looking seed can still be dead inside if stored badly
- It cannot catch very good fakes that look identical to real seeds
- Lighting, camera quality, and dirty hands can affect the photo and cause wrong results
- Different seed varieties look different, so the model needs separate training for each crop and each country
- Fake sellers may change their tricks once they know how the AI works

6. What next
- Add a germination test helper: "Put 20 seeds in wet cloth, take photo in 3 days, AI counts how many sprouted"
- Add a seller rating system: farmers can rate sellers as trusted / not trusted, like a seed TripAdvisor
- Add SMS / USSD for farmers without smartphones: send batch number by SMS, get "Real" or "Fake" reply
- Expand to fertilizer: check if fertilizer is real or mixed with sand
- Partner with governments and seed companies to create a continent-wide genuine seed database


7. Acknowledgments
Existing solutions like mPedigree, Kenya Seed Company, and SeedCodex verify the seed _bag_ using scratch codes sent by SMS. My project is different because it verifies the _seeds themselves_ using image AI, which works even for loose seeds sold without a bag, and even when a fake seller copies a real bag and code.
Inspired by reports on fake seeds in African agriculture and the Building AI course. If I use open-source code, I will credit TensorFlow, Streamlit, OpenCV, Tesseract OCR, and any public seed image datasets used. Photos will be collected with farmers' and sellers' permission.


APPENDIX: CODES FOR THE APP

A. Folder structure
FakeSeed-Detector/
  train.py
  app.py
  ocr_check.py
  sms_simulator.py
  dataset/
    genuine/  -> photos of real seeds
    fake/     -> photos of fake seeds
B. `train.py` — Train the CNN
train.py - Train FakeSeed Detector model
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2
)

train_data = train_datagen.flow_from_directory(
    'dataset', target_size=(150,150),
    batch_size=32, class_mode='binary', subset='training'
)
val_data = train_datagen.flow_from_directory(
    'dataset', target_size=(150,150),
    batch_size=32, class_mode='binary', subset='validation'
)

model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(150,150,3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')  # 0 = Fake, 1 = Genuine
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(train_data, validation_data=val_data, epochs=15)
model.save('fakeseed_model.h5')
print("Model saved! Classes:", train_data.class_indices)
C. `app.py` — Phone App (Streamlit)
app.py - Run with: streamlit run app.py
import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

st.title("🌱 FakeSeed Detector")
st.write("Take a photo of your seeds on a white cloth")

model = load_model('fakeseed_model.h5')
uploaded = st.file_uploader("Upload seed photo", type=['jpg','png','jpeg'])

if uploaded:
    img = Image.open(uploaded)
    st.image(img, caption="Your Seeds", use_column_width=True)
    img_resized = img.resize((150,150))
    img_array = np.array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    score = model.predict(img_array)[0][0]

    if score > 0.5:
        st.success(f"✅ GENUINE SEED - {score*100:.1f}%")
        st.write("Safe to plant!")
    else:
        st.error(f"⚠️ FAKE / BAD SEED - {(1-score)*100:.1f}%")
        st.write("Do NOT plant. Ask seller for refund.")
D. `ocr_check.py` — Read Batch Number From Bag
ocr_check.py - Read batch number from seed bag
import cv2
import pytesseract
import re

REAL_BATCHES = {
    "WH505-2024-112": "Western Seed - GENUINE",
    "SC719-2025-042": "Seed Co - GENUINE",
    "DK8031-2025-019": "Dekalb - GENUINE",
}

def check_bag(bag_photo_path):
    img = cv2.imread(bag_photo_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    text = pytesseract.image_to_string(gray)
    print("Text found on bag:", text)
    match = re.search(r'[A-Z]{2,4}\d+-\d{4}-\d+', text)
    if not match:
        print("⚠️ No batch number found - bag may be fake!")
        return
    batch = match.group(0)
    print(f"Batch found: {batch}")
    if batch in REAL_BATCHES:
        print(f"✅ GENUINE - {REAL_BATCHES[batch]}")
    else:
        print("❌ FAKE / UNKNOWN BATCH - Do not buy!")

check_bag('seed_bag.jpg')
E. `sms_simulator.py` — For Farmers Without Smartphones
sms_simulator.py - Demo without Twilio, works offline
REAL_BATCHES = {
    "WH505-2024-112": "Western Seed WH505 Maize",
    "SC719-2025-042": "Seed Co SC719 Maize",
}

print("=== FakeSeed Detector SMS ===")
print("Type HELP for instructions, EXIT to quit\n")

while True:
