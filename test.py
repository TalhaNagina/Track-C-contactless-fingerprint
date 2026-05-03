from google.auth import default

creds, project = default()
print("Authenticated project:", project)
