from fastapi import FastAPI, UploadFile, File, HTTPException
from torchvision import transforms
import torch.nn as nn
import torch
import io
from PIL import Image, ImageOps, ImageStat, UnidentifiedImageError
import uvicorn


app = FastAPI(title='Fashion_MNIST_exam2')

CLASS_NAMES = {
    0: "T-shirt/top (Футболка/Топ)",
    1: "Trouser (Брюки)",
    2: "Pullover (Пуловер)",
    3: "Dress (Платье)",
    4: "Coat (Пальто)",
    5: "Sandal (Сандалии)",
    6: "Shirt (Рубашка)",
    7: "Sneaker (Кроссовки)",
    8: "Bag (Сумка)",
    9: "Ankle boot (Ботильоны)"
}


class FashionMNIST(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.conv2 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 14 * 14, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        return x


device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = FashionMNIST()
model.load_state_dict(
    torch.load('fashion-mnist-exam2.pth', map_location=device, weights_only=True)
)
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor()
])


@app.post('/predict', response_model=dict)
async def predict_image(file: UploadFile = File(...)):
    image_data = await file.read()

    try:
        img = Image.open(io.BytesIO(image_data)).convert('L')
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail='Файл не является изображением')

    # в Fashion-MNIST фон чёрный, поэтому светлый фон инвертируем
    if ImageStat.Stat(img).mean[0] > 127:
        img = ImageOps.invert(img)

    tensor_img = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        pred_id = model(tensor_img).argmax(dim=1).item()

    return {'class_name': CLASS_NAMES[pred_id]}


if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port=8000)