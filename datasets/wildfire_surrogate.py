from torch.utils.data import Dataset
import torch
import numpy as np

class wildfire_surrogate(Dataset):
    """
        Prepare WRF-SFIRE surrogate dataset with 7 input channels (fire area, u wind, v wind, RH, T, terrain, fuel) and 1 output channel (fire arrival times in (T,T+dT) at 25 m resolution 
    """
    def __init__(self, file_name, transform=None):
        """_summary_

        Args:
            file_name (String): Filename for the numpy file that contains the data arrays
            transform (torchvision.transform, optional): Any transformations that must be applied to the data. Defaults to None.
                                                         Same transform is applied to both the input (X's) and the output (Y's).
        """
        self.file_name = file_name
        self.file = np.load(self.file_name)
        self.data = torch.tensor(self.file[:,:,:,0].astype(np.float32))        
        self.data_y = torch.tensor(self.file[:,:,:,1:].astype(np.float32))   
        self.transform = transform
        
    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        image = self.data[idx,:,:].unsqueeze(0)
        image_y = self.data_y[idx,:,:,:].permute(2,0,1)

        if self.transform:
            image = self.transform(image)
            image_y = self.transform(image_y)

        return image, image_y
