import matplotlib.pyplot as plt
import numpy as np

def visualizing_2d_vector_arrows(x, y, grid_size=10):
    """
    Visualizes 2D vectors (x, y) starting from a coordinate grid.
    """
    # 1. Create the grid of starting points (Origin of the arrows)
    X, Y = np.meshgrid(np.linspace(-grid_size, grid_size, 15), 
                       np.linspace(-grid_size, grid_size, 15))
    
    # 2. Define the vector components (U, V) 
    # For now, we'll use your inputs x and y as the constant direction
    U = np.full_like(X, x)
    V = np.full_like(Y, y)
    
    # 3. Plotting
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.quiver(X, Y, U, V, color='teal', angles='xy', scale_units='xy', scale=1)
    
    # Formatting the plot
    ax.set_xlim(-grid_size-1, grid_size+1)
    ax.set_ylim(-grid_size-1, grid_size+1)
    ax.grid(True, linestyle='--')
    ax.set_aspect('equal')
    ax.set_title(f"Vector Field: [{x}, {y}]")
    
    plt.show()

# Example usage:
visualizing_2d_vector_arrows(2, 3)
