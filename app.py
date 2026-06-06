from diffusers import StableDiffusionPipeline
import torch

print("Loading model...")

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5"
)

prompt = input("Enter image prompt: ")

image = pipe(prompt).images[0]

image.save("generated_image.png")

print("Image generated successfully!")