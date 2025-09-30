from typing import List
import random
from PIL import Image, ImageDraw, ImageFont
from encoded_dataset import load_dataset
from bandit import LinUCB
# Mock image data - in practice this would be your actual image dataset
class ImageDatabase:
    def __init__(self):
        # Generate some mock PIL images for demonstration
        self.images = load_dataset()
        self.user_preferences = []  # Store user feedback
        self.bandit = LinUCB(self.images.features, 1.0)
    
    def get_image(self, image_id: int) -> Image.Image:
        """Get image by ID"""
        dataset = self.images.imgs
        if image_id not in range(len(dataset)):
            raise Exception("Image not found")
        return dataset[image_id][0]
    
    def reset(self):
        self.bandit.reset()
    
    def get_recommendations(self, n_items: int) -> List[int]:
        return [self.bandit.choose_arm() for _ in range(n_items)]
    
    def add_preference(self, image_id: int, liked: bool):
        dataset = self.images.imgs
        assert image_id in range(len(dataset))
        """Add user preference"""
        self.user_preferences.append({
            'image_id': image_id,
            'liked': liked
        })
        self.bandit.update(image_id, int(liked))
        if len(self.bandit.history) % 10 == 0:
            print("Save bandit")
            self.bandit.save(f"data/bandit_{len(self.bandit.history)}.pkt")