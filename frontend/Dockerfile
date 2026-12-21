FROM node:22-alpine AS builder

WORKDIR /app

# Copy dependency manifests first for build layer caching
COPY package.json package-lock.json ./

# Clean installation matching package-lock.json
RUN npm ci

# Copy application source and build static production bundle
COPY . .
RUN npm run build

FROM nginx:1.27-alpine

COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=builder /app/dist /usr/share/nginx/html

EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]
