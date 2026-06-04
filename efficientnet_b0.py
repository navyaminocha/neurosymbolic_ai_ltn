import os
from cv2 import transform
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import torch 
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms
from torchvision.models import (
    EfficientNet_B0_Weights,
    efficientnet_b0
)
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
import numpy as np

df = pd.read_csv("data/train.csv")
import joblib

#1 first I've deleted all duplicates image for each target name
pivot_df = df.pivot(
    index="image_path",
    columns="target_name",
    values="target"
).reset_index()

#2 then I've merged the pivoted dataframe with the original dataframe to get the meta data for each image
meta_cols = [
    "image_path",
    "State",
    "Species",
    "Pre_GSHH_NDVI",
    "Height_Ave_cm"
]

meta_df = df[meta_cols].drop_duplicates()

final_df = meta_df.merge(
    pivot_df,
    on="image_path"
)

print(final_df.head())
print(final_df.shape)

#3 Encoding the categorical variables
state_encoder = LabelEncoder()
species_encoder = LabelEncoder()

final_df["State"] = state_encoder.fit_transform(final_df["State"])
final_df["Species"] = species_encoder.fit_transform(final_df["Species"])

#4 scaling all values 
target_cols = [
    "Dry_Clover_g",
    "Dry_Dead_g",
    "Dry_Green_g",
    "Dry_Total_g",
    "GDM_g"
]

#5 train/test split and scaling/augemnting training data 
train_df, val_df = train_test_split(
    final_df,
    test_size=0.2,
    random_state=42
)

target_scaler = StandardScaler()

train_df[target_cols] = target_scaler.fit_transform(
    train_df[target_cols]
)

val_df[target_cols] = target_scaler.transform(
    val_df[target_cols]
)
joblib.dump(
    target_scaler,
    "target_scaler.pkl"
)
my_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

#6 Creating dataset class-> multimodal dataset with both image and metadata-> merging
class BiomassDataset(Dataset):

    def __init__(self, dataframe):

        self.df = dataframe

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]


        image_path = os.path.join(
        "data",
        "Images",
        row["image_path"]
        )

        image = Image.open(image_path).convert("RGB")

        image = my_transform(image)

        metadata = torch.tensor([
            row["Pre_GSHH_NDVI"],
            row["Height_Ave_cm"],
            row["State"],
            row["Species"]
        ], dtype=torch.float32)

        target = torch.tensor([
            row["Dry_Clover_g"],
            row["Dry_Dead_g"],
            row["Dry_Green_g"],
            row["Dry_Total_g"],
            row["GDM_g"]
        ], dtype=torch.float32)

        return image, metadata, target
    

#7 MobileNet Feature Extractor

class BiomassModel(nn.Module):

    def __init__(self):
        super().__init__()


        backbone = efficientnet_b0(
    weights=EfficientNet_B0_Weights.DEFAULT
        )

                
        self.image_encoder = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1,1))

        self.meta_net = nn.Sequential(
            nn.Linear(4,32),
            nn.ReLU(),
            nn.Linear(32,32)
        )
        self.fusion = nn.Sequential(
            nn.Linear(1312,256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256,5)
        )
    def forward(self, image, metadata):

        img_feat = self.image_encoder(image)

        img_feat = self.pool(img_feat)

        img_feat = torch.flatten(
            img_feat,
            start_dim=1
        )

        meta_feat = self.meta_net(metadata)

        fused = torch.cat(
            [img_feat, meta_feat],
            dim=1
        )

        output = self.fusion(fused)

        return output
    

#8 Training the Model

train_dataset = BiomassDataset(train_df)
val_dataset = BiomassDataset(val_df)

train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=16,
    shuffle=False
)

model = BiomassModel()

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

num_epochs = 30

best_val_loss = float("inf")

for epoch in range(num_epochs):

   
    model.train()

    running_loss = 0.0

    for image, metadata, target in train_loader:

        optimizer.zero_grad()

        pred = model(
            image,
            metadata
        )

        clover = pred[:,0]
        dead   = pred[:,1]
        green  = pred[:,2]
        total  = pred[:,3]

        rule1 = torch.relu(clover - total)
        rule2 = torch.relu(dead - total)
        rule3 = torch.relu(green - total)

        logic_loss = (
            rule1.mean()
            + rule2.mean()
            + rule3.mean()
        )

        mse_loss = criterion(
            pred,
            target
        )

        loss = mse_loss + 0.3* logic_loss

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    train_loss = running_loss / len(train_loader)

#9 Validation and Evaluation
    model.eval()

    val_loss = 0.0

    with torch.no_grad():

        for image, metadata, target in val_loader:

            pred = model(
                image,
                metadata
            )

            mse_loss = criterion(
                pred,
                target
            )

            val_loss += mse_loss.item()

    val_loss /= len(val_loader)

    print(
        f"Epoch {epoch+1}/{num_epochs} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f}"
    )

   
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
        model.state_dict(),
        "best_efficientnet_biomass.pth"
            )

print("\nTraining Complete")
print(f"Best Validation Loss: {best_val_loss:.4f}")

model.load_state_dict(
    torch.load("best_efficientnet_biomass.pth")
)

model.eval()

violations = 0
total_predictions = 0

with torch.no_grad():

    for image, metadata, target in val_loader:

        pred = model(image, metadata)

        clover = pred[:,0]
        dead   = pred[:,1]
        green  = pred[:,2]
        total  = pred[:,3]

        violations += (
            (clover > total).sum()
            + (dead > total).sum()
            + (green > total).sum()
        ).item()

        total_predictions += len(pred)

print("Rule Violations:", violations)
print("Validation Samples:", total_predictions)

all_preds = []
all_targets = []

with torch.no_grad():

    for image, metadata, target in val_loader:

        pred = model(image, metadata)

        all_preds.append(
            pred.numpy()
        )

        all_targets.append(
            target.numpy()
        )

all_preds = np.vstack(all_preds)
all_targets = np.vstack(all_targets)

mae = mean_absolute_error(
    all_targets,
    all_preds
)

r2 = r2_score(
    all_targets,
    all_preds
)

print("MAE:", mae)
print("R2 Score:", r2)

target_names = ['Dry_Clover_g', 'Dry_Dead_g', 'Dry_Green_g', 'Dry_Total_g', 'GDM_g']

# Collect predictions and actuals during validation
model.eval()
all_preds = []
all_targets = []

with torch.no_grad():

    for images, metadata, targets in val_loader:

        outputs = model(images, metadata)

        all_preds.append(outputs.numpy())
        all_targets.append(targets.numpy())

all_preds = np.vstack(all_preds)
all_targets = np.vstack(all_targets)

# Inverse transform back to grams
all_preds_raw = target_scaler.inverse_transform(all_preds)
all_targets_raw = target_scaler.inverse_transform(all_targets)

# Per-target metrics
print(f"{'Target':<20} {'MAE (g)':>10} {'R²':>10} {'Max Error (g)':>15}")
print("-" * 58)
for i, name in enumerate(target_names):
    mae = mean_absolute_error(all_targets_raw[:, i], all_preds_raw[:, i])
    r2  = r2_score(all_targets_raw[:, i], all_preds_raw[:, i])
    max_err = np.max(np.abs(all_targets_raw[:, i] - all_preds_raw[:, i]))
    print(f"{name:<20} {mae:>10.2f} {r2:>10.4f} {max_err:>15.2f}")


