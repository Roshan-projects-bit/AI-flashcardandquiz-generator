
terraform {
  required_version = ">= 1.5.0"

  required_providers {
    docker = {
      source  = "kreuzwerker/docker"
      version = "~> 4.7.0"
    }
  }
}

provider "docker" {
  host = "npipe:////./pipe/dockerDesktopLinuxEngine"
}


# Look up the image that is already built locally.
data "docker_image" "app" {
  name = "ai-flashcard-quiz:1.0"
}

# Display the existing image ID.
output "app_image_id" {
  value = data.docker_image.app.id
}


# Adopt existing persistent volumes into Terraform.

resource "docker_volume" "database" {
  name = "ai_flashcard_db"
}

resource "docker_volume" "uploads" {
  name = "ai_flashcard_uploads"
}

resource "docker_volume" "models" {
  name = "ai_flashcard_models"
}

# Create a dedicated network for the Terraform-managed application.

resource "docker_network" "app_network" {
  name   = "ai-flashcard-terraform-network"
  driver = "bridge"
}

resource "docker_container" "app" {
  name  = "ai-flashcard-terraform"
  image = data.docker_image.app.id

  env = [
    "SECRET_KEY=${var.secret_key}",
    "FLASK_DEBUG=0",
    "HF_HOME=/home/appuser/.cache/huggingface"
  ]

  ports {
    internal = 5000
    external = 5000
  }

  volumes {
    volume_name    = docker_volume.database.name
    container_path = "/app/database"
  }

  volumes {
    volume_name    = docker_volume.uploads.name
    container_path = "/app/uploads"
  }

  volumes {
    volume_name    = docker_volume.models.name
    container_path = "/home/appuser/.cache/huggingface"
  }

  networks_advanced {
    name = docker_network.app_network.name
  }

  restart = "unless-stopped"
}