import numpy as np
from PIL import Image
from transformers import BlipProcessor,BlipForConditionalGeneration
import torch
processor=BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model=BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
device="cuda"if torch.cuda.is_available() else "cpu"
model=model.to(device)
model.eval()
def generate_caption(image_path:str,max_new_tokens:int=50)->str:
    image=Image.open(image_path).convert("RGB")
    inputs=processor(images=image,return_tensors="pt").to(device)
    with torch.no_grad():
        output_ids=model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=5,
            early_stopping=True,
        )
    caption=processor.decode(output_ids[0],skip_special_tokens=True)
    return caption
if __name__=="__main__":
    image_path=r"C:\Users\chika\Desktop\codsoft\codsoft_task3\image.jpg"
    caption=generate_caption(image_path)
    print("generated caption:",caption)