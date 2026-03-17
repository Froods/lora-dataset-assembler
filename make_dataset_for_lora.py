import os
from PIL import Image
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration

# Configuration
DATASET_PATH = "./my_tattoo_images"
TRIGGER_WORD = "BLKWRK" 

# BLIP is very stable on Mac CPU
device = torch.device("cpu")
print(f"Using device: {device}")

print("Loading BLIP model (stable and bug-free)...")
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device)

def generate_caption(image_path):
    raw_image = Image.open(image_path).convert('RGB')

    # Unconditional captioning
    inputs = processor(raw_image, return_tensors="pt").to(device)
    
    out = model.generate(**inputs, max_new_tokens=20)
    description = processor.decode(out[0], skip_special_tokens=True)
    
    # Clean up AI language
    clean_desc = (description.strip().lower()
                  .replace("a tattoo of", "")
                  .replace("a drawing of", "")
                  .replace("an illustration of", "")
                  .replace("stencil", "")
                  .replace("tattoo", "")
                  .rstrip('.'))
    
    # Final LoRA format
    final_caption = (
        f"A {TRIGGER_WORD} style tattoo stencil of {clean_desc.strip()}, "
        "isolated on white background, high contrast black lines, no shading."
    )
    return final_caption

def process_folder():
    if not os.path.exists(DATASET_PATH):
        os.makedirs(DATASET_PATH)
        print(f"Folder {DATASET_PATH} created. Add images and restart.")
        return

    files = [f for f in os.listdir(DATASET_PATH) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
    if not files:
        print(f"No images found in {DATASET_PATH}")
        return

    print(f"Processing {len(files)} images...")
    for filename in files:
        img_path = os.path.join(DATASET_PATH, filename)
        txt_path = os.path.splitext(img_path)[0] + ".txt"
        
        print(f"Processing: {filename}...")
        try:
            caption = generate_caption(img_path)
            with open(txt_path, "w") as f:
                f.write(caption)
        except Exception as e:
            print(f"Error on {filename}: {e}")

if __name__ == "__main__":
    process_folder()
    print("\n✅ All done! Your .txt files are ready for WaveSpeed.ai")