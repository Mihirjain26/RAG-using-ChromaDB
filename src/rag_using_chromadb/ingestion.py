from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader,TextLoader

def load_pdf(file_path):
    loader= PyPDFLoader(str(file_path))
    documents=loader.load()
    return documents

def load_txt(file_path):
    loader=TextLoader(str(file_path),encoding="utf-8")
    documents=loader.load()
    return documents

def load_documents(directory):
    directory=Path(directory)
    if not directory.exists():
        raise FileNotFoundError(
            f"Directory not found: {directory}"
        )

    if not directory.is_dir():
        raise NotADirectoryError(
            f"Expected a directory: {directory}"
        )

    documents=[]

    for file_path in directory.iterdir():
        if not file_path.is_file():
            continue
        try:

            if file_path.suffix.lower()==".pdf":
                documents.extend(load_pdf(file_path))

            elif file_path.suffix.lower()==".txt":
                documents.extend(load_txt(file_path))

        except Exception as e:
            print(f"Failed to load {file_path.name}: {e}")

    if not documents:
        raise ValueError(
            "No documents were successfully loaded."
        )
    
    return documents