# Frontend image: nginx serving the static client. Build context is the repo root.
FROM nginx:1.27-alpine
COPY frontend/nginx.conf /etc/nginx/conf.d/default.conf
COPY client/ /usr/share/nginx/html/
EXPOSE 3000
