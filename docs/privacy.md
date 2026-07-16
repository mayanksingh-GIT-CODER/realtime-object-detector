# Privacy and responsible use

## Data flow

- Desktop frames remain in local process memory unless the user explicitly selects video or JSONL output.
- The Streamlit app processes uploaded/captured bytes in memory and contains no persistence call.
- No cloud inference, analytics SDK, face embedding, or identity database is included.

## Limits

Face and person detection are probabilistic and sensitive to pose, lighting, occlusion, and camera quality. Privacy blur may miss a face. Review output before publishing it.

Do not use this demonstration for surveillance, identity decisions, access control, policing, safety systems, or demographic inference. Obtain consent before processing other people's images.
