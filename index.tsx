/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { GoogleGenAI } from '@google/genai';

const EMBEDDING_MODELS = [
  'text-embedding-004',
  'embedding-001',
];
const DB_STORAGE_KEY = 'vectorDB';

// Main controls
const modelSelect = document.getElementById('model-select') as HTMLSelectElement;
const textInput = document.getElementById('text-input') as HTMLTextAreaElement;
const generateButton = document.getElementById('generate-button') as HTMLButtonElement;
const outputElement = document.getElementById('output') as HTMLPreElement;
const addToDbButton = document.getElementById('add-to-db-button') as HTMLButtonElement;

// File controls
const fileInput = document.getElementById('file-input') as HTMLInputElement;
const processFileButton = document.getElementById('process-file-button') as HTMLButtonElement;
const fileStatus = document.getElementById('file-status') as HTMLParagraphElement;

// DB controls
const dbCountElement = document.getElementById('db-count') as HTMLSpanElement;
const dbContentsElement = document.getElementById('db-contents') as HTMLUListElement;
const queryInput = document.getElementById('query-input') as HTMLTextAreaElement;
const queryButton = document.getElementById('query-button') as HTMLButtonElement;
const queryResultsElement = document.getElementById('query-results') as HTMLDivElement;
const clearDbButton = document.getElementById('clear-db-button') as HTMLButtonElement;
const exportDbButton = document.getElementById('export-db-button') as HTMLButtonElement;
const importDbInput = document.getElementById('import-db-input') as HTMLInputElement;

// RAG controls
const chatHistoryElement = document.getElementById('chat-history') as HTMLDivElement;
const chatInputElement = document.getElementById('chat-input') as HTMLTextAreaElement;
const chatSendButton = document.getElementById('chat-send-button') as HTMLButtonElement;

// RAG Settings controls
const topKSlider = document.getElementById('top-k-slider') as HTMLInputElement;
const topKValue = document.getElementById('top-k-value') as HTMLSpanElement;
const thresholdSlider = document.getElementById('threshold-slider') as HTMLInputElement;
const thresholdValue = document.getElementById('threshold-value') as HTMLSpanElement;


// In-memory vector database
let vectorDB: { text: string; embedding: number[] }[] = [];
// Store the last successful embedding result
let lastEmbeddingResult: { text: string; embedding: number[] } | null = null;
// Store the chat history
type ChatMessage = {
  role: 'user' | 'model';
  parts: string;
  context?: { text: string; similarity: number }[];
};
const chatHistory: ChatMessage[] = [];

// --- DB Persistence ---
function saveDB() {
    try {
        const dbString = JSON.stringify(vectorDB);
        localStorage.setItem(DB_STORAGE_KEY, dbString);
    } catch(e) {
        console.error("Failed to save DB to localStorage:", e);
        alert("Could not save the database. Your browser's localStorage might be full or disabled.");
    }
}

function loadDB() {
    try {
        const dbString = localStorage.getItem(DB_STORAGE_KEY);
        if (dbString) {
            vectorDB = JSON.parse(dbString);
            renderDBContents();
            if (vectorDB.length > 0) {
              queryButton.disabled = false;
              chatSendButton.disabled = false;
            }
        }
    } catch(e) {
        console.error("Failed to load DB from localStorage:", e);
        // If parsing fails, clear the corrupted data
        localStorage.removeItem(DB_STORAGE_KEY);
    }
}

function clearDB() {
    if (confirm("Are you sure you want to delete the entire database? This action cannot be undone.")) {
        vectorDB = [];
        saveDB(); // Persist the empty state
        renderDBContents();
        queryButton.disabled = true;
        chatSendButton.disabled = true;
        queryResultsElement.innerHTML = '<p>Database cleared.</p>';
    }
}

function deleteDBItem(index: number) {
    vectorDB.splice(index, 1);
    saveDB();
    renderDBContents();
    if (vectorDB.length === 0) {
        queryButton.disabled = true;
        chatSendButton.disabled = true;
    }
}

function exportDB() {
    if (vectorDB.length === 0) {
        alert("Database is empty. Nothing to export.");
        return;
    }
    const dbString = JSON.stringify(vectorDB, null, 2);
    const blob = new Blob([dbString], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `vector-database-${new Date().toISOString()}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
}

function importDB(event: Event) {
    const file = (event.target as HTMLInputElement).files?.[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = (e) => {
        try {
            const text = e.target?.result as string;
            const importedData = JSON.parse(text);

            // Basic validation
            if (!Array.isArray(importedData) || !importedData.every(item => 'text' in item && 'embedding' in item && Array.isArray(item.embedding))) {
                throw new Error("Invalid file format. Expected an array of {text, embedding} objects.");
            }

            if (confirm(`This will overwrite your current database with ${importedData.length} new items. Are you sure?`)) {
                vectorDB = importedData;
                saveDB();
                renderDBContents();
                queryButton.disabled = vectorDB.length === 0;
                chatSendButton.disabled = vectorDB.length === 0;
                alert(`Successfully imported ${vectorDB.length} items.`);
            }
        } catch (err) {
            console.error("Failed to import database:", err);
            alert(`Error importing database: ${err instanceof Error ? err.message : 'Unknown error'}`);
        } finally {
             // Reset input to allow re-uploading the same file
            (event.target as HTMLInputElement).value = '';
        }
    };
    reader.onerror = () => {
        alert("Failed to read the file.");
        (event.target as HTMLInputElement).value = '';
    };
    reader.readAsText(file);
}


function populateModels() {
  for (const model of EMBEDDING_MODELS) {
    const option = document.createElement('option');
    option.value = model;
    option.textContent = model;
    modelSelect.appendChild(option);
  }
}

function displayOutput(data: object | string, isError = false) {
  outputElement.classList.toggle('error', isError);
  if (typeof data === 'string') {
    outputElement.textContent = data;
  } else {
    outputElement.textContent = JSON.stringify(data, null, 2);
  }
}

async function embedContent() {
  const selectedModel = modelSelect.value;
  const contentToEmbed = textInput.value;

  if (!contentToEmbed.trim()) {
    displayOutput('Error: Please enter text to embed.', true);
    return;
  }

  // Reset state for new generation
  lastEmbeddingResult = null;
  addToDbButton.disabled = true;
  generateButton.disabled = true;
  generateButton.textContent = 'Generating...';
  displayOutput('Generating embedding...');

  try {
    const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
    // FIX: The 'content' parameter is now 'contents' for embedContent.
    const response = await ai.models.embedContent({
      model: selectedModel,
      contents: contentToEmbed,
    });
    
    displayOutput(response);

    lastEmbeddingResult = {
      text: contentToEmbed,
      // FIX: The response object property is 'embeddings' and it is an array.
      embedding: response.embeddings[0].values,
    };
    addToDbButton.disabled = false;
  } catch (e) {
    console.error('An error occurred:', e);
    const errorMessage = e instanceof Error ? e.message : 'An unknown error occurred.';
    displayOutput(`Error: ${errorMessage}`, true);
  } finally {
    generateButton.disabled = false;
    generateButton.textContent = 'Generate Embedding';
  }
}

function addToDB() {
  if (!lastEmbeddingResult) return;

  if (vectorDB.some(entry => entry.text === lastEmbeddingResult!.text)) {
    alert('This text is already in the database.');
    return;
  }

  vectorDB.push(lastEmbeddingResult);
  saveDB(); // Persist changes
  lastEmbeddingResult = null;
  addToDbButton.disabled = true;

  renderDBContents();
  queryButton.disabled = false;
  chatSendButton.disabled = false;
}

function renderDBContents() {
  dbCountElement.textContent = vectorDB.length.toString();
  dbContentsElement.innerHTML = ''; 

  const isEmpty = vectorDB.length === 0;

  if (isEmpty) {
    const li = document.createElement('li');
    li.textContent = 'Database is empty.';
    dbContentsElement.appendChild(li);
  }
  
  clearDbButton.disabled = isEmpty;
  exportDbButton.disabled = isEmpty;

  vectorDB.forEach((item, index) => {
    const li = document.createElement('li');
    
    const textElement = document.createElement('p');
    textElement.textContent = item.text;
    
    const deleteButton = document.createElement('button');
    deleteButton.textContent = 'Delete';
    deleteButton.className = 'delete-item-button';
    deleteButton.onclick = () => deleteDBItem(index);
    
    li.appendChild(textElement);
    li.appendChild(deleteButton);
    dbContentsElement.appendChild(li);
  });
}

// --- Document Processing ---

function splitTextIntoChunks(text: string, chunkSize: number, chunkOverlap: number): string[] {
    if (chunkOverlap >= chunkSize) {
        throw new Error("chunkOverlap must be less than chunkSize");
    }

    const chunks: string[] = [];
    let i = 0;
    while (i < text.length) {
        const end = i + chunkSize;
        chunks.push(text.substring(i, end));
        i += chunkSize - chunkOverlap;
    }
    return chunks;
}

async function processFile() {
  const file = fileInput.files?.[0];
  if (!file) {
    fileStatus.textContent = 'Please select a file first.';
    return;
  }

  processFileButton.disabled = true;
  fileStatus.textContent = `Reading file: ${file.name}...`;

  try {
    const text = await file.text();
    fileStatus.textContent = 'Splitting text into chunks...';
    
    const chunks = splitTextIntoChunks(text, 500, 50);
    fileStatus.textContent = `Found ${chunks.length} chunks. Embedding...`;

    const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
    // Embed all chunks in a single batch request
    const response = await ai.models.embedContent({
      model: modelSelect.value,
      contents: chunks,
    });

    const embeddings = response.embeddings;
    if (embeddings.length !== chunks.length) {
        throw new Error("Number of embeddings doesn't match number of chunks.");
    }

    let addedCount = 0;
    for (let i = 0; i < chunks.length; i++) {
        const text = chunks[i];
        // Avoid adding duplicate chunks
        if (!vectorDB.some(entry => entry.text === text)) {
            vectorDB.push({
                text: text,
                embedding: embeddings[i].values,
            });
            addedCount++;
        }
    }
    
    if (addedCount > 0) {
      saveDB(); // Persist changes
    }
    renderDBContents();
    queryButton.disabled = false;
    chatSendButton.disabled = false;
    fileStatus.textContent = `Successfully added ${addedCount} new chunks from ${file.name} to the database.`;

  } catch(e) {
    console.error('An error occurred during file processing:', e);
    const errorMessage = e instanceof Error ? e.message : 'An unknown error occurred.';
    fileStatus.textContent = `Error: ${errorMessage}`;
  } finally {
    processFileButton.disabled = false;
    fileInput.value = ''; // Reset file input
  }
}


// --- Vector Math ---
function dotProduct(vecA: number[], vecB: number[]): number {
  let product = 0;
  for (let i = 0; i < vecA.length; i++) {
    product += vecA[i] * vecB[i];
  }
  return product;
}

function magnitude(vec: number[]): number {
  let sum = 0;
  for (let i = 0; i < vec.length; i++) {
    sum += vec[i] * vec[i];
  }
  return Math.sqrt(sum);
}

function cosineSimilarity(vecA: number[], vecB: number[]): number {
  if (vecA.length !== vecB.length) {
      throw new Error("Vectors must be of the same length");
  }
  const product = dotProduct(vecA, vecB);
  const magA = magnitude(vecA);
  const magB = magnitude(vecB);
  if (magA === 0 || magB === 0) {
      return 0;
  }
  return product / (magA * magB);
}

// --- Query Logic ---
async function queryDB() {
  const queryText = queryInput.value;
  if (!queryText.trim()) {
    queryResultsElement.innerHTML = '<p class="error">Please enter a query.</p>';
    return;
  }
  if (vectorDB.length === 0) {
    queryResultsElement.innerHTML = '<p class="error">The database is empty.</p>';
    return;
  }

  queryButton.disabled = true;
  queryButton.textContent = 'Querying...';
  queryResultsElement.innerHTML = '<p>Generating query embedding and searching...</p>';

  try {
    const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
    // FIX: The 'content' parameter is now 'contents' for embedContent.
    const response = await ai.models.embedContent({
      model: modelSelect.value,
      contents: queryText,
    });
    // FIX: The response object property is 'embeddings' and it is an array.
    const queryEmbedding = response.embeddings[0].values;

    const results = vectorDB.map(item => ({
      text: item.text,
      similarity: cosineSimilarity(queryEmbedding, item.embedding),
    }));

    results.sort((a, b) => b.similarity - a.similarity);

    displayQueryResults(results.slice(0, 5)); 

  } catch (e) {
    console.error('An error occurred during query:', e);
    const errorMessage = e instanceof Error ? e.message : 'An unknown error occurred.';
    queryResultsElement.innerHTML = `<p class="error">Error: ${errorMessage}</p>`;
  } finally {
    queryButton.disabled = false;
    queryButton.textContent = 'Query DB';
  }
}

function displayQueryResults(results: { text: string; similarity: number }[]) {
  queryResultsElement.innerHTML = '';
  if (results.length === 0) {
    queryResultsElement.innerHTML = '<p>No results found.</p>';
    return;
  }

  for (const result of results) {
    const item = document.createElement('div');
    item.className = 'result-item';
    item.innerHTML = `
      <p><span class="score">Similarity Score: ${result.similarity.toFixed(4)}</span></p>
      <p>"${result.text}"</p>
    `;
    queryResultsElement.appendChild(item);
  }
}

// --- RAG Chat Logic ---

function renderChatHistory() {
  chatHistoryElement.innerHTML = '';
  for (const message of chatHistory) {
      const messageDiv = document.createElement('div');
      messageDiv.className = `chat-message ${message.role}-message`;

      const p = document.createElement('p');
      p.textContent = message.parts;
      messageDiv.appendChild(p);

      if (message.role === 'model' && message.context) {
          const contextToggle = document.createElement('div');
          contextToggle.className = 'context-toggle';
          contextToggle.textContent = 'View Context';
          const contextDetails = document.createElement('div');
          contextDetails.className = 'context-details';

          message.context.forEach(ctx => {
              const item = document.createElement('div');
              item.className = 'context-item';
              item.innerHTML = `<span class="score">Similarity: ${ctx.similarity.toFixed(4)}</span><p>${ctx.text}</p>`;
              contextDetails.appendChild(item);
          });

          contextToggle.addEventListener('click', () => {
              contextDetails.classList.toggle('visible');
              contextToggle.textContent = contextDetails.classList.contains('visible') ? 'Hide Context' : 'View Context';
          });

          messageDiv.appendChild(contextToggle);
          messageDiv.appendChild(contextDetails);
      }
      chatHistoryElement.appendChild(messageDiv);
  }
  chatHistoryElement.scrollTop = chatHistoryElement.scrollHeight;
}

async function sendChatMessage() {
  const userQuestion = chatInputElement.value;
  if (!userQuestion.trim()) return;

  chatHistory.push({ role: 'user', parts: userQuestion });
  // Add a placeholder for the model's response which we will update live
  chatHistory.push({ role: 'model', parts: '...' });
  renderChatHistory();

  chatInputElement.value = '';
  chatSendButton.disabled = true;
  chatSendButton.textContent = '...';

  // Get a direct reference to the last message element's text part for streaming
  const allMessages = chatHistoryElement.querySelectorAll('.chat-message');
  const lastMessageEl = allMessages[allMessages.length - 1];
  const lastMessageTextEl = lastMessageEl?.querySelector('p');

  if (!lastMessageTextEl) {
    console.error("Could not find the model's message element to stream to.");
    chatHistory.pop(); // remove placeholder
    renderChatHistory();
    chatSendButton.disabled = false;
    chatSendButton.textContent = 'Send';
    return;
  }

  try {
      // 1. Embed the user's question
      const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
      const embedResponse = await ai.models.embedContent({
          model: modelSelect.value,
          contents: userQuestion,
      });
      const queryEmbedding = embedResponse.embeddings[0].values;

      // 2. Find the most relevant documents in the DB (Retrieval)
      const allResults = vectorDB.map(item => ({
          text: item.text,
          similarity: cosineSimilarity(queryEmbedding, item.embedding),
      }));

      allResults.sort((a, b) => b.similarity - a.similarity);

      // Filter by threshold and take top K
      const similarityThreshold = parseFloat(thresholdSlider.value);
      const topK = parseInt(topKSlider.value, 10);
      
      const relevantResults = allResults
        .filter(res => res.similarity >= similarityThreshold)
        .slice(0, topK);

      // 3. Construct the prompt with history and context (Augmentation)
      const contextString = relevantResults.length > 0
        ? relevantResults.map(r => r.text).join('\n\n---\n\n')
        : "No relevant context found.";

      const historyString = chatHistory
        .slice(0, -2) // Exclude user's latest and model's placeholder
        .map(msg => `${msg.role}: ${msg.parts}`)
        .join('\n');

      const augmentedPrompt = `You are a helpful assistant. Based on the chat history and the provided context, answer the user's latest question. If the context does not contain the information, say "I cannot answer this question based on the provided context."

Chat History:
${historyString}

Context:
${contextString}

User's latest question:
${userQuestion}
`;

      // 4. Call the generative model and stream the response
      const stream = await ai.models.generateContentStream({
          model: 'gemini-2.5-flash',
          contents: augmentedPrompt,
      });

      let fullResponseText = '';
      lastMessageTextEl.textContent = ''; // Clear the '...' placeholder
      
      for await (const chunk of stream) {
        const chunkText = chunk.text;
        fullResponseText += chunkText;
        lastMessageTextEl.textContent = fullResponseText;
        // Keep the chat scrolled to the bottom
        chatHistoryElement.scrollTop = chatHistoryElement.scrollHeight;
      }

      // 5. Update the official chat history object with the final response
      chatHistory[chatHistory.length - 1] = {
          role: 'model',
          parts: fullResponseText,
          context: relevantResults
      };
      
      // 6. Re-render one last time to add the 'View Context' button
      renderChatHistory();

  } catch (e) {
      console.error('An error occurred during RAG chat:', e);
      const errorMessage = e instanceof Error ? e.message : 'An unknown error occurred.';
      chatHistory[chatHistory.length - 1] = {
        role: 'model',
        parts: `Error: ${errorMessage}`
      };
      renderChatHistory();
  } finally {
      chatSendButton.disabled = false;
      chatSendButton.textContent = 'Send';
  }
}

function setupRAGSettings() {
  topKSlider.addEventListener('input', () => {
    topKValue.textContent = topKSlider.value;
  });
  thresholdSlider.addEventListener('input', () => {
    thresholdValue.textContent = parseFloat(thresholdSlider.value).toFixed(2);
  });
}

function main() {
  populateModels();
  loadDB(); // Load database on startup
  setupRAGSettings();

  generateButton.addEventListener('click', embedContent);
  addToDbButton.addEventListener('click', addToDB);
  processFileButton.addEventListener('click', processFile);
  queryButton.addEventListener('click', queryDB);
  clearDbButton.addEventListener('click', clearDB);
  exportDbButton.addEventListener('click', exportDB);
  importDbInput.addEventListener('change', importDB);
  chatSendButton.addEventListener('click', sendChatMessage);
  chatInputElement.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendChatMessage();
    }
  });

  textInput.value = 'The quick brown fox jumps over the lazy dog.';
}

main();
