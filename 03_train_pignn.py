import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv
from torch_geometric.loader import DataLoader
import torch_geometric

# ==============================================================================
# 1. Unified Model Architecture
# ==============================================================================
class PowerGridGNN(nn.Module):
    def __init__(self, in_dim=4, hidden_dim=64, edge_dim=2, out_dim=1):
        super().__init__()
        self.conv1 = GATv2Conv(in_dim, hidden_dim, edge_dim=edge_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv2 = GATv2Conv(hidden_dim, hidden_dim, edge_dim=edge_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, x, edge_index, edge_attr=None):
        if edge_attr is not None:
            h = F.gelu(self.conv1(x, edge_index, edge_attr=edge_attr))
        else:
            h = F.gelu(self.conv1(x, edge_index))
        h = self.norm1(h)
        
        if edge_attr is not None:
            h = h + F.gelu(self.conv2(h, edge_index, edge_attr=edge_attr))
        else:
            h = h + F.gelu(self.conv2(h, edge_index))
        h = self.norm2(h)
        
        # Nominal per-unit voltage baseline (1.0 p.u.) + learned offset
        out = 1.0 + self.out_proj(h)
        return out

# ==============================================================================
# 2. Physics-Informed Loss with Unit Normalization
# ==============================================================================
class PhysicsInformedLoss(nn.Module):
    def __init__(self, lambda_p=1e-3, lambda_q=1e-3, s_base=100.0):
        super().__init__()
        self.mse = nn.MSELoss()
        self.lambda_p = lambda_p
        self.lambda_q = lambda_q
        self.s_base = s_base

    def forward(self, pred_v, batch):
        target_v = batch.y.view(-1, 1)
        loss_data = self.mse(pred_v, target_v)

        # Convert MW / MVAR power injections to per-unit (p.u.)
        p_inj = batch.x[:, 0:1] / self.s_base
        q_inj = batch.x[:, 1:2] / self.s_base
        theta = batch.x[:, 3:4]

        row, col = batch.edge_index
        r = batch.edge_attr[:, 0:1]
        x_imp = batch.edge_attr[:, 1:2]

        denom = r**2 + x_imp**2 + 1e-8
        g = r / denom
        b = -x_imp / denom

        v_i = pred_v[row]
        v_j = pred_v[col]
        theta_diff = theta[row] - theta[col]

        p_ij = v_i * v_j * (g * torch.cos(theta_diff) + b * torch.sin(theta_diff))
        q_ij = v_i * v_j * (g * torch.sin(theta_diff) - b * torch.cos(theta_diff))

        p_calc = torch.zeros_like(pred_v).scatter_add_(0, row.unsqueeze(-1), p_ij)
        q_calc = torch.zeros_like(pred_v).scatter_add_(0, row.unsqueeze(-1), q_ij)

        loss_physics_p = torch.mean((p_calc - p_inj) ** 2)
        loss_physics_q = torch.mean((q_calc - q_inj) ** 2)

        total_loss = loss_data + self.lambda_p * loss_physics_p + self.lambda_q * loss_physics_q
        return total_loss

# ==============================================================================
# 3. Training Execution Routine
# ==============================================================================
def train_pignn():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using compute device: {device}")

    dataset_path = r"D:\gridflow ai\grid_snapshots.pt"
    if not os.path.exists(dataset_path):
        dataset_path = r"D:\GridFlow_Project\grid_snapshots.pt"
    if not os.path.exists(dataset_path):
        dataset_path = "grid_snapshots.pt"

    dataset = torch.load(dataset_path, weights_only=False)
    sample = dataset[0]
    in_dim = sample.x.shape[1] if hasattr(sample, 'x') and sample.x is not None else 4
    edge_dim = sample.edge_attr.shape[1] if hasattr(sample, 'edge_attr') and sample.edge_attr is not None else 2

    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    model = PowerGridGNN(in_dim=in_dim, hidden_dim=64, edge_dim=edge_dim, out_dim=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    criterion = PhysicsInformedLoss(lambda_p=1e-3, lambda_q=1e-3)

    print("\n--- Starting Corrected Training Loop ---")
    model.train()
    for epoch in range(1, 101):
        total_loss = 0.0
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad()

            edge_attr = getattr(batch, 'edge_attr', None)
            pred = model(batch.x, batch.edge_index, edge_attr)

            loss = criterion(pred, batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch.num_graphs

        avg_loss = total_loss / len(dataset)
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d}/100 | Loss: {avg_loss:.8f}")

    save_path = r"D:\gridflow ai\pignn_best_model.pt"
    if not os.path.exists(os.path.dirname(save_path)):
        save_path = "pignn_best_model.pt"

    checkpoint = {
        'model_state_dict': model.state_dict(),
        'hidden_dim': 64,
        'epoch': 100,
        'loss': avg_loss
    }
    torch.save(checkpoint, save_path)
    print(f"\nTraining complete! Clean checkpoint saved to: {save_path}")

if __name__ == '__main__':
    train_pignn()