/**
 * Pasted images for the chat.
 *
 * Ctrl+V with an image on the clipboard attaches it to the next message. Each
 * image is redrawn onto a canvas no larger than MAX_SIDE pixels and kept as a
 * PNG data URL: the server letterboxes it again to the run's --image-size, so
 * nothing finer than this is ever read, and the request stays small. Images
 * live in `state.pendingImages` until sent, then on the user turn itself
 * (`msg.images`), which `sendMessage` turns into OpenAI-style content parts.
 */

import { state } from './state.js';

const MAX_SIDE = 1024;

/** Image files on a paste event's clipboard. */
function clipboardImages(event) {
    const items = Array.from(event.clipboardData?.items || []);
    return items
        .filter((item) => item.kind === 'file' && item.type.startsWith('image/'))
        .map((item) => item.getAsFile())
        .filter(Boolean);
}

/** A file as a PNG data URL, scaled to fit MAX_SIDE. */
function toDataUrl(file) {
    return new Promise((resolve, reject) => {
        const url = URL.createObjectURL(file);
        const image = new Image();
        image.onload = () => {
            const scale = Math.min(1, MAX_SIDE / Math.max(image.width, image.height));
            const canvas = document.createElement('canvas');
            canvas.width = Math.max(1, Math.round(image.width * scale));
            canvas.height = Math.max(1, Math.round(image.height * scale));
            canvas.getContext('2d').drawImage(image, 0, 0, canvas.width, canvas.height);
            URL.revokeObjectURL(url);
            resolve(canvas.toDataURL('image/png'));
        };
        image.onerror = () => {
            URL.revokeObjectURL(url);
            reject(new Error('The pasted image could not be read.'));
        };
        image.src = url;
    });
}

/**
 * Paste handler for the chat input. Text on the same clipboard still pastes
 * normally; only the images are taken.
 */
export async function handleImagePaste(event) {
    const files = clipboardImages(event);
    if (!files.length) return;
    if (!event.clipboardData.getData('text/plain')) event.preventDefault();
    for (const file of files) {
        try {
            state.pendingImages.push(await toDataUrl(file));
        } catch (error) {
            console.error('[Images]', error);
        }
    }
    renderPendingImages();
}

/** Take the pending images for a message being sent. */
export function takePendingImages() {
    const images = state.pendingImages;
    state.pendingImages = [];
    renderPendingImages();
    return images;
}

/** The strip of thumbnails above the input, each with a remove button. */
export function renderPendingImages() {
    const container = document.querySelector('.input-container');
    if (!container) return;
    let strip = container.querySelector('.pending-images');
    if (!state.pendingImages.length) {
        if (strip) strip.remove();
        return;
    }
    if (!strip) {
        strip = document.createElement('div');
        strip.className = 'pending-images';
        strip.addEventListener('click', (event) => {
            const button = event.target.closest('.pending-image-remove');
            if (!button) return;
            state.pendingImages.splice(Number(button.dataset.index), 1);
            renderPendingImages();
        });
        container.prepend(strip);
    }
    strip.innerHTML = state.pendingImages.map((src, index) => `
        <span class="pending-image">
            <img src="${src}" alt="Pasted image ${index + 1}">
            <button class="pending-image-remove" data-index="${index}"
                    title="Remove image" aria-label="Remove image">&times;</button>
        </span>`).join('');
}
