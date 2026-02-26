from setuptools import setup, find_packages

setup(
    name="comfyui-flux2-dev",
    version="0.1.0",
    description="ComfyUI nodes for Flux 2 Dev LoRA training and inference",
    author="MAHIL K R",
    author_email="mahilkr246810@gmail.com",
    url="https://github.com/krmahil/comfyui-flux2-dev",
    packages=find_packages(),
    install_requires=[
        "torch>=2.1.0",
        "torchvision>=0.16.0",
        "transformers>=4.36.0",
        "diffusers>=0.30.0",
        "peft>=0.7.0",
        "accelerate>=0.25.0",
        "safetensors>=0.4.0",
        "Pillow>=9.0.0",
        "numpy>=1.24.0",
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.10",
)
