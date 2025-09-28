FROM --platform=linux/amd64 mcr.microsoft.com/azure-functions/python:4-python3.11

# Set the working directory
WORKDIR /home/site/wwwroot

# Copy the requirements file
COPY requirements.txt .

# Install PyTorch with the CPU-only index URL
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Expose port 80
EXPOSE 80

# Copy the rest of the application code
COPY . .


# Start the application using gunicorn
CMD ["gunicorn", "-b", "0.0.0.0:80", "app:app", "--worker-class", "aiohttp.GunicornWebWorker"]
