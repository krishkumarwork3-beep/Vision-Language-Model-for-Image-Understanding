import gradio as gr
from transformers import Blip2Processor, Blip2ForConditionalGeneration
from PIL import Image
import torch

# Load model once
processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
model = Blip2ForConditionalGeneration.from_pretrained(
    "Salesforce/blip2-opt-2.7b", torch_dtype=torch.float16
)
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

def process_image(image, question):
    image = Image.fromarray(image).convert("RGB")
    
    # Generate Caption
    caption_inputs = processor(image, return_tensors="pt").to(device, torch.float16)
    caption_ids = model.generate(**caption_inputs, max_new_tokens=50)
    caption = processor.batch_decode(caption_ids, skip_special_tokens=True)[0].strip()
    
    # Answer Question if provided
    if question and question.strip():
        qa_inputs = processor(image, question, return_tensors="pt").to(device, torch.float16)
        qa_ids = model.generate(**qa_inputs, max_new_tokens=30)
        answer = processor.batch_decode(qa_ids, skip_special_tokens=True)[0].strip()
    else:
        answer = "No question provided"
    
    return caption, answer

# Create Gradio Interface
interface = gr.Interface(
    fn=process_image,
    inputs=[
        gr.Image(label="Upload Image"),
        gr.Textbox(label="Ask a Question about the Image (optional)")
    ],
    outputs=[
        gr.Textbox(label="Generated Caption"),
        gr.Textbox(label="Answer to Your Question")
    ],
    title="Vision Language Model - Image Understanding",
    description="Upload an image to get an automatic caption, and optionally ask a question about it."
)

interface.launch()