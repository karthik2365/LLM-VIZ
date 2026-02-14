// backend route for LLM generation
import { NextRequest, NextResponse } from 'next/server';

export async function POST(req: NextRequest) {
  try {
    const { prompt, showVisualization } = await req.json();

    const encoder = new TextEncoder();
    const stream = new ReadableStream({
      async start(controller) {
        try {
          // Call Ollama with streaming
          const response = await fetch('http://localhost:11434/api/generate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              model: 'llama3.2:latest',
              prompt: prompt,
              stream: true,
              options: {
                temperature: 0.7,
                top_p: 0.9,
                num_predict: 50,
              }
            })
          });

          if (!response.ok) {
            throw new Error(`Ollama error: ${response.status}`);
          }

          const reader = response.body?.getReader();
          if (!reader) {
            throw new Error('No reader available');
          }

          let fullResponse = '';
          let tokenCount = 0;

          while (true) {
            const { done, value } = await reader.read();

            if (done) break;

            const chunk = new TextDecoder().decode(value);
            const lines = chunk.split('\n').filter(line => line.trim());

            for (const line of lines) {
              try {
                const data = JSON.parse(line);
                const token = data.response;

                if (token) {
                  fullResponse += token;
                  tokenCount++;

                  // Slow down for visualization - add delay between tokens
                  await new Promise(resolve => setTimeout(resolve, 600));

                  // Send each token with visualization data
                  const visualizationData = {
                    type: 'token',
                    token: token,
                    tokenIndex: tokenCount,
                    fullResponse: fullResponse,
                    // For demo - simulate embeddings and probabilities
                    // In production, you'd get these from the model
                    embedding: generateDemoEmbedding(token),
                    probabilities: generateDemoProbabilities(token),
                  };

                  controller.enqueue(encoder.encode(`data: ${JSON.stringify(visualizationData)}\n\n`));
                }

                if (data.done) {
                  controller.enqueue(encoder.encode(`data: ${JSON.stringify({ type: 'done', fullResponse })}\n\n`));
                }
              } catch (e) {
                // Skip invalid JSON
              }
            }
          }
        } catch (error) {
          controller.enqueue(encoder.encode(`data: ${JSON.stringify({ type: 'error', error: String(error) })}\n\n`));
        } finally {
          controller.close();
        }
      }
    });

    return new Response(stream, {
      headers: {
        'Content-Type': 'text/event-stream',
        'Cache-Control': 'no-cache',
        'Connection': 'keep-alive',
      },
    });
  } catch (error) {
    return NextResponse.json({ error: String(error) }, { status: 500 });
  }
}

// Demo functions - simulate embeddings and probabilities
// In production, you'd get these from the actual model
function generateDemoEmbedding(token: string): number[] {
  const dim = 8;
  const seed = token.split('').reduce((acc, char) => acc + char.charCodeAt(0), 0);
  const embedding = [];
  for (let i = 0; i < dim; i++) {
    const value = Math.sin(seed * (i + 1) * 0.1) * 0.5;
    embedding.push(Math.round(value * 100) / 100);
  }
  return embedding;
}

function generateDemoProbabilities(currentToken: string): { token: string; probability: number }[] {
  // Common English words as possible next tokens
  const commonTokens = [
    'the', 'a', 'is', 'was', 'are', 'were', 'been', 'be',
    'to', 'of', 'in', 'for', 'on', 'with', 'at', 'by',
    'and', 'or', 'but', 'if', 'then', 'so', 'because',
    'it', 'this', 'that', 'these', 'those',
    'I', 'you', 'he', 'she', 'we', 'they', 'my', 'your',
    'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
    'can', 'could', 'should', 'may', 'might', 'must',
    'not', 'no', 'yes', 'all', 'some', 'any', 'one', 'two',
    'cat', 'dog', 'bird', 'fish', 'tree', 'flower', 'sun', 'moon',
    'sat', 'ran', 'jumped', 'ate', 'slept', 'went', 'came', 'saw',
    'hello', 'goodbye', 'please', 'thank', 'sorry', 'great', 'nice'
  ];

  // Generate probabilities based on current token
  const probabilities: { token: string; probability: number }[] = [];
  const currentSeed = currentToken.split('').reduce((acc, c) => acc + c.charCodeAt(0), 0);

  // Shuffle and pick top 8
  const shuffled = [...commonTokens].sort(() => Math.random() - 0.5);
  const selected = shuffled.slice(0, 8);

  // Generate pseudo-random probabilities that sum to 1
  let remaining = 1;
  selected.forEach((tok, idx) => {
    const prob = idx === selected.length - 1
      ? remaining
      : Math.random() * remaining * 0.6;
    probabilities.push({ token: tok, probability: Math.round(prob * 1000) / 1000 });
    remaining -= prob;
  });

  return probabilities.sort((a, b) => b.probability - a.probability);
}
